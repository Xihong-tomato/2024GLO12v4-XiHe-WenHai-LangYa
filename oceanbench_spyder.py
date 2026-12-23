# -*- coding: utf-8 -*-
"""Spyder 远程读取 OceanBench 预报。只在内存中处理，不写出预报文件。

在 Spyder 的 IPython 控制台运行 %pip install oceanbench==0.7.0
安装后重启内核。该版本需要 Python 3.12.9 或以上。
文档 https://oceanbench.edito.eu/documentation/api/datasets/challenger/
"""
from datetime import datetime, timedelta
import numpy as np

# %% 在这里选择数据。首次运行只读取一个批次中的一天。
MODEL = "wenhai"                    # glo12 / xihe / wenhai / langya
FIRST_DAY = "2024-01-03"            # 第一个预报有效日，2024 年的星期三
LEAD = 1                            # 从 1 开始，LangYa 最长 7 天，其他 10 天
DEPTH_M = 147.41                     # 两层之间用线性插值，None 取最浅层
VARS = ("thetao", "so")             # 还可选择 uo、vo、zos，zos 不随深度变化
BOX = (105, 160, 0, 40)             # 西、东、南、北，单位为度


# %% 从已打开的数据集中先裁剪，再计算。只保留目标层附近的数据。
def select_field(source, first, lead, depth_m, variables, box):
    west, east, south, north = box
    part = source[list(variables)].sel(
        first_day_datetime=first, lead_day_index=lead - 1,
        latitude=slice(south, north), longitude=slice(west, east),
    )
    if not part.sizes["latitude"] or not part.sizes["longitude"]:
        raise ValueError("区域为空，请检查经纬度范围。")
    if "depth" in part.dims:
        z = np.asarray(part.depth.values, dtype=float)
        if not np.all(np.diff(z) > 0):
            raise ValueError("深度坐标未按升序排列。")
        target = z[0] if depth_m is None else float(depth_m)
        if not z[0] <= target <= z[-1]:
            raise ValueError(f"深度超出范围 {z[0]:.3f} 到 {z[-1]:.3f} m。")
        i = int(np.argmin(abs(z - target)))
        if abs(z[i] - target) <= 0.0001:
            part = part.isel(depth=i)
        else:
            j = int(np.searchsorted(z, target))
            # 先只选两层，避免读取整根水柱。缺测值保持为 NaN。
            part = part.isel(depth=slice(j - 1, j + 1)).interp(
                depth=target, assume_sorted=True
            )
            part.attrs["depth_interpolation_m"] = (float(z[j - 1]), float(z[j]))
    result = part.compute(scheduler="threads", num_workers=2)
    return result.assign_coords(valid_date=first + timedelta(days=lead - 1))


def read_field(model=MODEL, first_day=FIRST_DAY, lead=LEAD,
               depth_m=DEPTH_M, variables=VARS, box=BOX):
    """返回一个已读入内存的 xarray.Dataset。first_day 指首个有效日。"""
    limits = {"glo12": 10, "xihe": 10, "wenhai": 10, "langya": 7}
    if model not in limits or not 1 <= lead <= limits[model]:
        raise ValueError("模型名或预报天数不正确，请查看脚本开头的选项。")
    first = datetime.strptime(first_day, "%Y-%m-%d")
    if first.year != 2024 or first.weekday() != 2:
        raise ValueError("请选择 2024 年的星期三，例如 2024-01-03。")
    if isinstance(variables, str):
        variables = (variables,)
    if not variables or set(variables) - {"thetao", "so", "uo", "vo", "zos"}:
        raise ValueError("请选择 thetao、so、uo、vo 或 zos。")
    import oceanbench
    opener = getattr(oceanbench.datasets.challenger, model)
    source = opener(first_day_datetimes=[first])
    try:
        return select_field(source, first, lead, depth_m, variables, box)
    finally:
        source.close()


# %% F5 运行后，直接在 Spyder 变量浏览器查看 T、S、lon、lat。
if __name__ == "__main__":
    ds = read_field()
    lon, lat = ds.longitude.values, ds.latitude.values
    T = ds.thetao.values if "thetao" in ds else None
    S = ds.so.values if "so" in ds else None
    print(ds)
    print(f"当前结果约占 {ds.nbytes / 1024**2:.2f} MiB，不含网络传输和临时数组。")

# %% 可选。逐周处理 52 批，每次只在内存保留一批。默认不执行。
# for week in range(52):
#     day = (datetime(2024, 1, 3) + timedelta(weeks=week)).strftime("%Y-%m-%d")
#     field = read_field(model="xihe", first_day=day, lead=3, variables="thetao")
#     print(day, field.valid_date.values, field.thetao.shape)
#     del field
