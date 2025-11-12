import numpy as np

import numpy as np
from typing import Union, Tuple

def _wrap180(angle_deg: Union[np.ndarray, float]) -> Union[np.ndarray, float]:
    """把任意角度 (度) 映射到 [-180, 180)。"""
    return ((angle_deg + 180.0) % 360.0) - 180.0

def spherical2RGB(theta: float, phi: float) -> Tuple[np.ndarray, np.ndarray]:
        theta = (theta + 180) % 360 - 90
        phi = -1 * ((phi + 180) % 360 - 180)
        theta = np.deg2rad(theta)
        phi = np.deg2rad(phi)

        nx = np.sin(theta) * np.cos(phi)
        ny = np.sin(theta) * np.sin(phi)
        nz = np.cos(theta)

        px = (1 + ny) / 2 * 255
        py = (1 + nz) / 2 * 255
        pz = (1 + nx) / 2 * 255

        rgb = np.array([px, py, pz], dtype=np.uint8)
        bgr = np.array([pz, py, px], dtype=np.uint8)
        return rgb, bgr


def RGB2spherical(color: np.ndarray,
                  order: str = 'rgb',
                  keep_unit: bool = True
                  ) -> Tuple[Union[np.ndarray, float], Union[np.ndarray, float]]:
    """
    反向對應 `spherical2RGB()` ── 由 RGB / BGR 還原球座標 (θ, φ)。

    參數
    ----
    color : np.ndarray
        形狀 (..., 3)，dtype 可為 uint8, float32/64 等。
    order : {'rgb', 'bgr'}, 預設 'rgb'
        指明通道順序；OpenCV 讀圖通常是 'bgr'。
    keep_unit : bool, 預設 True
        若輸入顏色不在單位球面，是否先投影回球面。
        True → 用 np.where 做歸一化；False → 直接計算角度。

    回傳
    ----
    theta, phi : np.ndarray or float
        與輸入 color 同樣的 broadcasting shape（去掉最後一維），
        單位為度，範圍保證在 [-180, 180)。
    """

    # 1. 轉為浮點 [0,1]
    c = color.astype(np.float64) / 255.0

    # 2. 還原 nx, ny, nz （R↔ny, G↔nz, B↔nx）
    if order.lower() == 'rgb':
        ny = c[..., 0] * 2.0 - 1.0
        nz = c[..., 1] * 2.0 - 1.0
        nx = c[..., 2] * 2.0 - 1.0
    elif order.lower() == 'bgr':
        nx = c[..., 0] * 2.0 - 1.0
        nz = c[..., 1] * 2.0 - 1.0
        ny = c[..., 2] * 2.0 - 1.0
    else:
        raise ValueError("order 必須為 'rgb' 或 'bgr'")

    # 3. 投影到單位球面（避免除零）
    if keep_unit:
        norm = np.sqrt(nx*nx + ny*ny + nz*nz)
        nx = np.where(norm > 0, nx / norm, 0.0)
        ny = np.where(norm > 0, ny / norm, 0.0)
        nz = np.where(norm > 0, nz / norm, 1.0)  # 全黑時指向北極

    # 4. 球面座標 → 弧度
    theta_adj = np.arccos(np.clip(nz, -1.0, 1.0))  # ∈ [0, π]
    phi_adj   = np.arctan2(ny, nx)                 # ∈ (-π, π]

    # 5. 平移／取反、轉度、wrap 到 [-180, 180)
    theta = _wrap180(np.rad2deg(theta_adj) - 90.0)
    phi   = _wrap180(np.rad2deg(phi_adj)) # org *-1

    return theta, phi


if __name__ == "__main__":
    from random import uniform
    bgr=np.array([245,123,100])
    th,ph = RGB2spherical(bgr, 'bgr')
    # 假設已有 spherical2RGB(theta, phi)
    _, bgr =spherical2RGB(0, -90)
    print(bgr)
    for _ in range(5):
        θ0, φ0 = uniform(-180, 180), uniform(-180, 180)
        rgb, _ = spherical2RGB(θ0, φ0)
        θ1, φ1 = RGB2spherical(rgb, 'rgb')
        rgb_back, _ = spherical2RGB(θ1, φ1)

        print(f"{np.allclose(rgb, rgb_back, atol=1)} | "
              f"θ0={θ0:.2f} → θ1={θ1:.2f}, "
              f"φ0={φ0:.2f} → φ1={φ1:.2f}")
