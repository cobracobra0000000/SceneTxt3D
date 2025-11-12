import cv2
import numpy as np
from typing import Tuple
import random
from utils import rgb_2_spherical, util
from PIL import Image
from utils.spherical_2_rgb import spherical2RGB
from utils.Image_transformer import ImageTransformer
from Gen2 import create_text_images, replace_white_with_color

def random_hsv_color(v_fixed=200):
    # OpenCV HSV 範圍：H ∈ [0,179], S ∈ [0,255], V ∈ [0,255]
    h = random.randint(0, 179)
    s = random.randint(0, 255)
    v = v_fixed
    return (h, s, v)

def calculate_average_brightness(image_path):
    """
    Calculate the average brightness of an image.
    
    Args:
        image_path (str): Path to the image file
    
    Returns:
        float: Average brightness of the image (0-255)
    """
    # Read the image
    img = cv2.imread(image_path)
    
    # 將 BGR 圖片轉換為 HSV 色彩空間
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # 取得 V (Value) 通道
    v_channel = hsv[:, :, 2]

    # 計算 V 通道的平均值
    avg_brightness = np.mean(v_channel)
    
    return avg_brightness


def largest_axis_aligned_rect(mask: np.ndarray) -> Tuple[int, int, int, int]:
    """
    在二值掩码 mask(0/非0) 中，找到水平/垂直对齐的最大内切矩形。
    返回 (x, y, w, h)。
    """
    rows, cols = mask.shape
    heights = np.zeros(cols, dtype=int)
    max_area = 0
    best = (0, 0, 0, 0)
    for i in range(rows):
        for j in range(cols):
            heights[j] = heights[j] + 1 if mask[i, j] else 0
        stack = []
        for j in range(cols + 1):
            h0 = heights[j] if j < cols else 0
            while stack and h0 < heights[stack[-1]]:
                top = stack.pop()
                width = j if not stack else j - stack[-1] - 1
                area = heights[top] * width
                if area > max_area:
                    max_area = area
                    h1 = heights[top]
                    w1 = width
                    x1 = stack[-1] + 1 if stack else 0
                    y1 = i - h1 + 1
                    best = (x1, y1, w1, h1)
            stack.append(j)
    return best

# def find_largest_same_gray_conn_comp(
#     gray: np.ndarray
# ) -> Tuple[np.ndarray, int, int]:
#     """
#     在单通道灰度图 gray 中，找出“同灰度且连通”的区域中面积最大的一块。
#     返回：
#       mask:    bool 数组, 最大区域的掩码
#       gray_val: int,       该区域的灰度值
#       area:    int,       区域像素数
#     """
#     h, w = gray.shape
#     unique_vals = np.unique(gray)
#     best_area = 0
#     best_mask = None
#     best_val = None

#     for val in unique_vals:
#         bin_mask = (gray == val).astype(np.uint8)
#         if bin_mask.sum() <= best_area:
#             continue

#         # 用 connectedComponentsWithStats 分割连通块
#         num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
#             bin_mask, connectivity=8)
#         for i in range(1, num_labels):
#             area = int(stats[i, cv2.CC_STAT_AREA])
#             if area > best_area:
#                 best_area = area
#                 best_val = int(val)
#                 best_mask = (labels == i)

#     if best_mask is None:
#         raise RuntimeError("找不到任何连通块")
#     return best_mask, best_val, best_area
def has_hole(mask: np.ndarray) -> bool:
    """
    检测二值掩码 mask 中是否存在“hole”（内部独立的背景岛）。
    返回 True 如果有 hole，否则 False。
    """
    # 转成 0/255 uint8
    m8 = (mask.astype(np.uint8)) * 255
    # 使用 CCOMP 获取轮廓及其层级关系
    contours, hierarchy = cv2.findContours(
        m8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return False
    # OpenCV 的 hierarchy 形状可能是 (1, N, 4) 或 (N, 1, 4)
    hier = hierarchy[0] if hierarchy.ndim == 3 else hierarchy
    # 层级数组里 [Next, Prev, First_Child, Parent]
    # 任何一个 Parent != -1 就说明有 hole
    return any(h[3] != -1 for h in hier)

def find_largest_same_gray_conn_comp(
    gray: np.ndarray
) -> Tuple[np.ndarray, int, int]:
    """
    在单通道灰度图 gray 中，找出“同灰度且连通”的区域中面积最大的一块。
    只保留面积最大的 3 个连通块，并基于 has_hole 检测逻辑，从中
    选出第一个不带 hole 的；如果前三大都有 hole，就退回最大的那块。
    返回：
      mask:    bool 数组, 最大区域的掩码
      gray_val: int,       该区域的灰度值
      area:    int,        区域像素数
    """
    unique_vals = np.unique(gray)
    top_regions = []    # 最多存 3 个条目：{'area','gray_val','mask'}
    min_area = float('inf')

    # 遍历每个灰度值
    for val in unique_vals:
        bin_mask = (gray == val).astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            bin_mask, connectivity=8)

        # 遍历该灰度值下的每个连通块
        for lbl in range(1, num_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])

            # 若 top_regions 少于 3 个，直接加入
            if len(top_regions) < 3:
                mask = (labels == lbl)
                top_regions.append({'area': area, 'gray_val': int(val), 'mask': mask})
                if len(top_regions) == 3:
                    min_area = min(r['area'] for r in top_regions)
                continue

            # 若已满 3 个，只有面积更大的才替换最小的
            if area > min_area:
                mask = (labels == lbl)
                # 找到当前最小区域的索引并替换
                smallest_idx = min(range(3), key=lambda i: top_regions[i]['area'])
                top_regions[smallest_idx] = {'area': area, 'gray_val': int(val), 'mask': mask}
                min_area = min(r['area'] for r in top_regions)

    if not top_regions:
        raise RuntimeError("找不到任何连通块")

    # 根据面积降序排序，优先考虑最大的
    top_regions.sort(key=lambda r: r['area'], reverse=True)

    # 在前三大里找第一个不带 hole 的
    for reg in top_regions:
        if not has_hole(reg['mask']):
            return reg['mask'], reg['gray_val'], reg['area']

    # 如果前三大都有 hole，就退回最大的那块
    best = top_regions[0]
    return best['mask'], best['gray_val'], best['area']

def find_max_inscribed_rect_and_center_rgb(
    img: np.ndarray,
    angle_step: float = 1.0
) -> Tuple[np.ndarray, Tuple[int, int, int]]:
    """
    返回：
      best_pts: numpy.ndarray (4×2) 浮点型，矩形四角坐标 [x, y]
      center_rgb: (R, G, B) 中心点的像素值
    """
    # 1. 最大同灰度连通区域
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask_region, gray_val, _ = find_largest_same_gray_conn_comp(gray)
    mask0 = mask_region.astype(np.uint8)

    # 2. 多角度取样找最大内切矩形
    h, w = mask0.shape
    center = (w / 2.0, h / 2.0)
    best_area = 0
    best_pts = None

    for angle in np.arange(0, 180, angle_step):
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        mask_r = cv2.warpAffine(mask0, M, (w, h),
                                flags=cv2.INTER_NEAREST,
                                borderValue=0)
        x, y, rw, rh = largest_axis_aligned_rect(mask_r)
        area_rect = rw * rh
        if area_rect <= best_area:
            continue

        # 逆旋转顶点回原图
        rect = np.array([[x, y, 1],
                         [x+rw, y, 1],
                         [x+rw, y+rh, 1],
                         [x, y+rh, 1]]).T  # 3×4
        M_inv = cv2.getRotationMatrix2D(center, -angle, 1.0)
        orig = M_inv.dot(rect)  # 2×4
        best_area = area_rect
        best_pts = orig.T       # 4×2

    if best_pts is None:
        raise RuntimeError("在区域内找不到内切矩形")

    pts32 = best_pts.astype(np.float32)

    # 1) 调用 minAreaRect，拿到真正的几何中心
    (center, (w_rect, h_rect), angle) = cv2.minAreaRect(pts32)
    cx, cy = center

    # 2) 四舍五入并裁剪到图像范围
    ix = int(round(cx))
    iy = int(round(cy))
    ix = max(0, min(ix, img.shape[1] - 1))
    iy = max(0, min(iy, img.shape[0] - 1))

    # 3) 读取该点的 BGR，再转成 (R,G,B)
    b, g, r = img[iy, ix]
    center_bgr = (b, g, r)


    return best_pts, center_bgr

def overlay_no_alpha(bg, fg, target):
    """
    將 fg 圖（BGR, 沒有 alpha）直接貼到 bg 圖上，
    使 fg 的中心對齊 bg 上的 target(x,y)，不做旋轉。
    """
    # 1. 確保 fg、bg 都是 BGR（三通道）
    if fg.ndim == 2:
        fg = cv2.cvtColor(fg, cv2.COLOR_GRAY2BGR)
    if bg.ndim == 2:
        bg = cv2.cvtColor(bg, cv2.COLOR_GRAY2BGR)

    th, tw = fg.shape[:2]
    tx, ty = target

    # 2. 計算貼圖 ROI 在背景上的座標
    x1 = int(tx - tw/2)
    y1 = int(ty - th/2)
    x2 = x1 + tw
    y2 = y1 + th
    h_bg, w_bg = bg.shape[:2]

    # 裁剪到背景邊界內
    x1c, y1c = max(0, x1), max(0, y1)
    x2c, y2c = min(w_bg, x2), min(h_bg, y2)
    if x1c >= x2c or y1c >= y2c:
        # 完全不在背景範圍內
        return bg

    # 對應到 fg 上的區域
    rx1, ry1 = x1c - x1, y1c - y1
    rx2, ry2 = rx1 + (x2c - x1c), ry1 + (y2c - y1c)

    roi_bg = bg[y1c:y2c, x1c:x2c]
    roi_fg = fg[ry1:ry2, rx1:rx2]

    # 3. 由前景 BGR 轉灰階、二值化成單通道 mask
    gray = cv2.cvtColor(roi_fg, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY)

    # 4. 複製前景到背景
    cv2.copyTo(roi_fg, mask, roi_bg)

    # 5. 把疊合後的區塊放回原圖
    bg[y1c:y2c, x1c:x2c] = roi_bg
    return bg

def rect_properties_rel_to_y_axis(
    pts: np.ndarray
) -> Tuple[Tuple[float, float], Tuple[float, float], float, float]:
    """
    给定一个 N×2 数组 pts（矩形顶点），计算：
      - 矩形中心 (cx, cy)
      - 矩形长宽 (w, h) —— w 一定是较长边
      - angle_x: 相对于水平 x 轴 的旋转角度，逆时针为正 (°)
      - angle_y: 相对于垂直 y 轴 的旋转角度，逆时针为正 (°)

    返回：( (cx, cy), (w, h), angle_x, angle_y )
    """
    # 1. 转为 float32 并调用 minAreaRect
    pts32 = pts.astype(np.float32)
    (cx, cy), (w, h), angle_x = cv2.minAreaRect(pts32)

    # 2. 保证 w 是“长边”，h 是“短边”
    if w < h:
        w, h = h, w
        angle_x += 90

    # 3. 规范 angle_x 到 [-90,  90)
    angle_x = (angle_x + 180) % 180  # 先到 [0,180)
    if angle_x >= 90:
        angle_x -= 180                 # 再到 [-90,90)

    # 4. 计算相对于 y 轴的角度 angle_y
    #    方法：angle_y = angle_x + 90，然后规范到 [-90,90)
    angle_y = (angle_x + 90) % 180
    if angle_y >= 90:
        angle_y -= 180

    return (cx, cy), (w, h), angle_x, angle_y

def get_rad(theta, phi, gamma):
    return (np.deg2rad(theta), np.deg2rad(phi), np.deg2rad(gamma))

# 重新定義 get_M 函數以獨立使用 (或從類別實例調用)
def get_M_standalone(width, height, theta, phi, gamma, dx, dy, dz):
    w, h = width, height
    # 在此函數內部計算焦距 f (假設與 ImageTransformer 內部邏輯一致)
    # 注意：原碼中 focal 的計算依賴 rgamma，當 gamma=0 時 focal=d
    # 這裡為了通用性，我們直接使用傳入的 dz 作為焦距 f
    # 如果需要完全複製類別行為，需要更仔細處理 focal 的計算
    f = dz if dz is not None else np.sqrt(h**2 + w**2) # 採用類別中的備用計算或傳入的 dz
    if f == 0: f = 1 # 避免除以零

    rtheta, rphi, rgamma = get_rad(theta, phi, gamma)

    # Projection 2D -> 3D matrix
    A1 = np.array([ [1, 0, -w/2],
                    [0, 1, -h/2],
                    [0, 0, 1],
                    [0, 0, 1]])

    # Rotation matrices around the X, Y, and Z axis
    RX = np.array([ [1, 0, 0, 0],
                    [0, np.cos(rtheta), -np.sin(rtheta), 0],
                    [0, np.sin(rtheta), np.cos(rtheta), 0],
                    [0, 0, 0, 1]])

    RY = np.array([ [np.cos(rphi), 0, -np.sin(rphi), 0],
                    [0, 1, 0, 0],
                    [np.sin(rphi), 0, np.cos(rphi), 0],
                    [0, 0, 0, 1]])

    RZ = np.array([ [np.cos(rgamma), -np.sin(rgamma), 0, 0],
                    [np.sin(rgamma), np.cos(gamma), 0, 0],
                    [0, 0, 1, 0],
                    [0, 0, 0, 1]])

    R = np.dot(np.dot(RX, RY), RZ)

    # Translation matrix
    T = np.array([  [1, 0, 0, dx],
                    [0, 1, 0, dy],
                    [0, 0, 1, f], # 使用計算出的 f 或傳入的 dz 作為 Z 平移
                    [0, 0, 0, 1]])

    # Projection 3D -> 2D matrix
    A2 = np.array([ [f, 0, w/2, 0],
                    [0, f, h/2, 0],
                    [0, 0, 1, 0]])

    # Final transformation matrix
    return np.dot(A2, np.dot(T, np.dot(R, A1)))


def calculate_horizontal_line_tilt(theta_deg, phi_deg, y_coord, width, height):
    """
    計算原始圖像中 y=y_coord 的水平線，在經過 theta 和 phi 旋轉後，
    相對於新圖像水平線的傾斜角度。

    Args:
        theta_deg (float): 繞 X 軸的旋轉角度 (度)。
        phi_deg (float): 繞 Y 軸的旋轉角度 (度)。
        y_coord (float): 原始水平線的 y 座標。
        width (int): 原始圖像寬度。
        height (int): 原始圖像高度。

    Returns:
        float: 變換後直線相對於水平線的角度 (度)。
               範圍在 (-180, 180]。0 度代表水平。
    """
    # 定義水平線的兩個端點 (齊次座標)
    p0 = np.array([0, y_coord, 1], dtype=np.float32)
    p1 = np.array([width, y_coord, 1], dtype=np.float32)

    # 使用 ImageTransformer 中的參數設定邏輯
    # dz 通常設為焦距，這裡模擬類別中的計算方式 (當 gamma=0)
    d = np.sqrt(height**2 + width**2)
    dz = d # 因為 gamma = 0
    focal = dz

    # 計算變換矩陣 M (gamma=0, dx=0, dy=0)
    M = get_M_standalone(width, height, theta_deg, phi_deg, 0, 0, 0, dz)

    # --- 方法一：直接應用 3x3 矩陣 ---
    h0 = M @ p0
    h1 = M @ p1

    # 透視除法
    # 檢查 w' 是否接近 0 (點是否投影到無窮遠)
    if abs(h0[2]) < 1e-6 or abs(h1[2]) < 1e-6:
        print(f"Warning: Point projected near infinity for y={y_coord}, theta={theta_deg}, phi={phi_deg}")
        return np.nan # 無法計算角度

    p0_prime = h0[:2] / h0[2]
    p1_prime = h1[:2] / h1[2]

    # --- 方法二：使用 cv2.perspectiveTransform (需要點在 [[[x,y]]] 格式) ---
    # points = np.array([[[0, y_coord], [width, y_coord]]], dtype=np.float32)
    # transformed_points = cv2.perspectiveTransform(points, M)
    # p0_prime = transformed_points[0][0]
    # p1_prime = transformed_points[0][1]
    # ------------------------------------

    # 計算差向量
    dxy = p1_prime - p0_prime

    # 計算相對於水平線的角度
    # atan2(dy, dx)
    angle_rad = np.arctan2(dxy[1], dxy[0])
    angle_deg = np.degrees(angle_rad)

    return angle_deg

def compute_common_bbox(img1, threshold=150):
    """
    計算兩張圖片中白色文字的共同邊界 (top, bottom, left, right)
    參數:
      img1, img2: 輸入影像，必須為灰階或單通道影像
      threshold: 判定白色的閾值 (預設200，可依需要調整)
    回傳:
      (top, bottom, left, right) 四個邊界座標
    """
    # 若影像為彩色，先轉換為灰階
    if len(img1.shape) > 2:
        img1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)

    # 找出兩張影像中像素值大於 threshold 的座標
    # np.where 回傳 (rows, cols)
    coords1 = np.where(img1 >= threshold)

    # 檢查是否有找到任何白色像素
    if coords1[0].size == 0:
        raise ValueError("找不到足夠的白色文字區域")

    # 分別計算每張影像的邊界 (注意：第一個維度為 row, 即 y；第二個為 col, 即 x)
    top1, bottom1 = np.min(coords1[0]), np.max(coords1[0])
    left1, right1 = np.min(coords1[1]), np.max(coords1[1])
    return top1, bottom1, left1, right1

# 範例：使用計算出的邊界來裁切兩張圖片
def crop_images_to_common_bbox(img1, top, bottom, left, right):
    cropped1 = img1[top:bottom+1, left:right+1]
    return cropped1


# Calculate and print average brightness of the source image
if __name__ == "__main__":
    normal_path = "frame.0000.normal_cam.png"
    src_pth = "frame.0000.color.jpg"
    src_img = cv2.imread(src_pth)
    # get img brightness so the color of the render text better fit the env
    brightness = calculate_average_brightness(src_pth)
    print(f"Average brightness of {src_pth}: {brightness}")

    # get rec box and color(bgr)
    normal_img = cv2.imread(normal_path)
    rect_pts, mean_bgr = find_max_inscribed_rect_and_center_rgb(normal_img, angle_step=1)
    
    # get rec parameters
    (center_scene, (w_scene, h_scene), angle_scene, angle_x) = rect_properties_rel_to_y_axis(rect_pts)
    h_scene = int(h_scene)
    w_scene = int(w_scene)

    # calculate 3d rotatated angle
    bgr = np.array(mean_bgr,dtype=float) # Tuple-<
    print('scene bgr', bgr)
    th,ph = rgb_2_spherical.RGB2spherical(bgr, 'bgr')
    print('scene angel', th, ph)
    angles = {"theta":0.75*th,"phi":0.75*ph}

    out = src_img.copy()
    cv2.polylines(out, [rect_pts.reshape(-1,1,2).astype(np.int32)],
                  True, (0,255,0), 2)
    cv2.imwrite("area.png", out)
    
    print("矩形四角座標：\n", rect_pts)
    print("內部平均 BGR 顏色：", mean_bgr)

    mask_s, _ = create_text_images(["Merry X'mas ", "a"],"fonts/ttf/Arial.ttf")
    # get first stage text-mask w,h, and center
    w_r = int(mask_s.width)
    h_r = int(mask_s.height)
    center_x, center_y = w_r / 2, h_r / 2
    print("textmask_wh", w_r, h_r)

    mask_s_bytes = mask_s.make_blob(format='PNG')
    nparr_s = np.frombuffer(mask_s_bytes, np.uint8)
    mask_s_cv = cv2.imdecode(nparr_s, cv2.IMREAD_COLOR)

    # first step 2d rotation 2 aligned with bbox
    cv2.imwrite("before_r.png", mask_s_cv)
    if int(angle_scene)==0 or True:
        T = cv2.getRotationMatrix2D((w_r/2, h_r/2),-angle_scene,1)
        print("2d rotate angle: ", -angle_scene)
    else:
        # Calculate delta angles
        delta_angle = calculate_horizontal_line_tilt(angles["theta"], angles["phi"], center_y, w_r, h_r)
        print("delta: ", delta_angle)
        T = cv2.getRotationMatrix2D((w_r/2, h_r/2),-angle_scene+delta_angle,1)
        print("2d rotate angle: ", -angle_scene+delta_angle)

    cos = np.abs(T[0, 0])
    sin = np.abs(T[0, 1])
        #    計算新的寬度和高度
    new_w = int((h_r * sin) + (w_r * cos))
    new_h = int((h_r * cos) + (w_r * sin))

        # 4. 調整旋轉矩陣以考慮平移
        #    因為畫布大小改變了，影像的中心也需要平移到新畫布的中心
        #    平移量 = 新中心 - 舊中心轉換到新座標系後的位移
    T[0, 2] += (new_w / 2) - center_x
    T[1, 2] += (new_h / 2) - center_y
    mask_s_cv = cv2.warpAffine(mask_s_cv, T, (new_w, new_h),
                                     flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT,
                                     borderValue=(0, 0, 0))
    top, bottom, left, right = compute_common_bbox(mask_s_cv)
    mask_s_cv = crop_images_to_common_bbox(mask_s_cv, top, bottom, left, right)
    cv2.imwrite("after_r.png", mask_s_cv)
    print(w_r,h_r)
    src_mask = ImageTransformer(mask_s_cv, (new_w, new_h))
    r_mask, r_w_h = src_mask.rotate_along_axis(phi=angles["phi"], 
                                                theta=angles["theta"], 
                                                gamma=0, 
                                                dx=5)
    
    print('text angel', angles.get("theta", 0),angles.get("phi", 0))

    # risize to the size of the bounding box of the scene (w,h) represent the scene area
    cv2.imwrite("first.png", r_mask)
    old_w = r_w_h[0]
    old_h = r_w_h[1]
    print("mask_wh:", (old_w, old_h), "scene_wh:", (w_scene, h_scene))
    ratio_w = w_scene/old_w
    ratio_h = h_scene/old_h

    if (ratio_w < ratio_h):
        new_h = int(old_h*ratio_w)
        new_w = w_scene
    elif (ratio_h <= ratio_w ):
        new_w = int(old_w*ratio_h)
        new_h = h_scene

    new_w, new_h = int(0.9*new_w), int(0.9*new_h)
    print("wh:", (new_w, new_h))
    r_mask = cv2.resize(r_mask, (new_w, new_h))

    cv2.imwrite("second.png", r_mask)
    r_mask_normal = r_mask.copy()

    hsv = random_hsv_color(v_fixed=brightness)

    # 轉成 numpy array 再用 cv2 轉 BGR
    _, bgr = spherical2RGB(theta=angles.get("theta", 0), phi=angles.get("phi", 0))
    hsv_np = np.uint8([[list(hsv)]])      # shape=(1,1,3)
    real_bgr = cv2.cvtColor(hsv_np, cv2.COLOR_HSV2BGR)[0,0]
    r_real_mask = replace_white_with_color(r_mask,real_bgr)
    print('text bgr', bgr)
    result = overlay_no_alpha(src_img, r_real_mask, target=center_scene)
    print("rotatate angle: ", angle_scene)
    cv2.imwrite('composed.png', result)

    # 貼上normal surface 顏色
    # bgr = [bgr[2],bgr[1], bgr[0]]
    r_3d_mask = replace_white_with_color(r_mask_normal, bgr)
    cv2.imwrite("mask.png",r_3d_mask)
    