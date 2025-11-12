import cv2, os, csv, json
import numpy as np
from typing import Tuple
import random, math
from pathlib import Path
from utils import rgb_2_spherical
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm
from utils.spherical_2_rgb import spherical2RGB
from utils.OpenGL_function import rotate_image, GLImageRotator
from utils.InternVL import ini_Model, Gen_Caption
from utils.get_pic_pth import collect_color_frames
from Gen2 import create_text_images, create_text_images_edit, create_text_images_ori, replace_white_with_color
from utils.find_inscribe import find_num_regions_inscribed_rects_and_centers
from utils.find_inscribe_modified import find_top2_inscribed_rect_and_center_rgb
from utils.util import build_path

def random_hsv_color(v_fixed=200):
    # OpenCV HSV 範圍：H ∈ [0,179], S ∈ [0,255], V ∈ [0,255]
    h = random.randint(0, 179)
    s = random.randint(0, 255)
    v = v_fixed
    
    if v_fixed <= 20:
        v = random.randint(180, 255)
    return (h, s, v)

def calculate_average_brightness_in_rect(image_path, rect_pts):
    """
    Calculate the average brightness of an image only within a specified quadrilateral.

    Args:
        image_path (str): Path to the image file.
        rect_pts (np.ndarray): Array of shape (4,2) specifying the corners of the rect (x,y).

    Returns:
        avg_brightness (float): Average V-channel value inside the polygon (0-255).
        area (float): Contour area of the polygon in pixels.
    """
    # 1. 讀圖並轉 HSV
    img = cv2.imread(image_path)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    v_channel = hsv[:, :, 2]

    # 2. 計算多邊形面積
    area = cv2.contourArea(rect_pts.astype(np.float32))

    # 3. 建立遮罩
    mask = np.zeros_like(v_channel, dtype=np.uint8)
    # rect_pts 需是整數
    pts = rect_pts.astype(np.int32)[None, :, :]
    cv2.fillPoly(mask, pts, 255)

    # 4. 只取遮罩範圍內的 V 通道值
    v_masked = v_channel[mask == 255]

    # 5. 計算平均亮度
    if v_masked.size == 0:
        avg_brightness = 0.0
    else:
        avg_brightness = float(np.mean(v_masked))

    return avg_brightness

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

def list_axis_aligned_rect(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    """
    在二值掩码 mask(0/非0) 中，找到所有水平/垂直对齐的内切矩形，
    依照面積(大到小)排序，並去除重複，回傳 [(x, y, w, h), ...]
    """
    rows, cols = mask.shape
    heights = np.zeros(cols, dtype=int)
    rects = []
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
                # rect: (x, y, w, h)
                x = stack[-1] + 1 if stack else 0
                y = i - heights[top] + 1
                w = width
                h = heights[top]
                rects.append((area, (x, y, w, h)))
            stack.append(j)
    # 依照面積排序，去除重複
    rects.sort(key=lambda x: x[0], reverse=True)
    seen = set()
    unique_rects = []
    for _, rect in rects:
        if rect not in seen:
            seen.add(rect)
            unique_rects.append(rect)
    return unique_rects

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
    在單通道灰階圖 gray 中，找出「同灰階值且連通」的區域中面積最大的一塊。
    只保留面積最大的 3 個連通區塊，並基於 has_hole 檢測邏輯，從中
    選出第一個不帶洞（hole）的；如果前三大都有洞，就退回最大的那塊。
    
    返回：
      mask:    bool 陣列, 最大區域的遮罩
      gray_val: int,       該區域的灰階值
      area:    int,        區域像素數
    """
    unique_vals = np.unique(gray)
    top_regions = []    # 最多存 3 個條目：{'area','gray_val','mask'}
    min_area = float('inf')

    # 遍歷每個灰階值
    for val in unique_vals:
        bin_mask = (gray == val).astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            bin_mask, connectivity=8)

        # 遍歷該灰階值下的每個連通塊
        for lbl in range(1, num_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])

            # 若 top_regions 少於 3 個，直接加入
            if len(top_regions) < 3:
                mask = (labels == lbl)
                top_regions.append({'area': area, 'gray_val': int(val), 'mask': mask})
                if len(top_regions) == 3:
                    min_area = min(r['area'] for r in top_regions)
                continue

            # 若已滿 3 個，只有面積更大的才替換最小的
            if area > min_area:
                mask = (labels == lbl)
                # 找到當前最小區域的索引並替換
                smallest_idx = min(range(3), key=lambda i: top_regions[i]['area'])
                top_regions[smallest_idx] = {'area': area, 'gray_val': int(val), 'mask': mask}
                min_area = min(r['area'] for r in top_regions)

    if not top_regions:
        raise RuntimeError("找不到任何連通塊")

    # 根據面積降序排序，優先考慮最大的
    top_regions.sort(key=lambda r: r['area'], reverse=True)

    # 在前三大裡找第一個不帶洞的
    for reg in top_regions:
        if not has_hole(reg['mask']):
            return reg['mask'], reg['gray_val'], reg['area']

    # 如果前三大都有洞，就退回最大的那塊
    best = top_regions[0]
    return best['mask'], best['gray_val'], best['area']

def paste_img(canvas, rect_pts, img):
    x_min, y_min = rect_pts[:, :2].min(axis=0)
    x_max, y_max = rect_pts[:, :2].max(axis=0)
    # 保證 img 是 PIL Image
    if isinstance(img, np.ndarray):
        img = Image.fromarray(img)
    # mode 一致
    if canvas.mode != img.mode:
        img = img.convert(canvas.mode)
    # 用 4-item box 明確指定貼上的區域(bbox 中心)
    x_min_new = (x_max + x_min - img.width) // 2
    x_max_new = (x_max + x_min + img.width) // 2
    y_min_new = (y_max + y_min - img.height) // 2
    y_max_new = (y_max + y_min + img.height) // 2
    box = (int(x_min_new), int(y_min_new), int(x_max_new), int(y_max_new))
    canvas.paste(img, box)
    return canvas

def render_text_to_mask(canvas, rect_pts, mask_s_cv, gl_rotator,
                        theta, phi, angle_scene, center_position = None,
                        debug_info=None):
    """
    將多個區塊的文字渲染到一張全黑的 text mask 上

    canvas: mask原圖 (H, W)
    rect_pts: text position (x, y)
    mask_s_cv: single mask of text without angle
    gl_rotator: GLImageRotator 實例
    """
    # 0. preprocessing & create blank image for paste
    x_min, y_min = rect_pts[:, :2].min(axis=0)
    x_max, y_max = rect_pts[:, :2].max(axis=0)
    mask_s_cv = cv2.resize(mask_s_cv, dsize = (int(x_max - x_min), int(y_max - y_min)))

    if isinstance(mask_s_cv, np.ndarray):
        pil_image = Image.fromarray(mask_s_cv).convert("RGB")
    else:
        pil_image = mask_s_cv  # 已經是 PIL.Image 的情況
    
    blank_img = Image.fromarray(np.zeros_like(canvas).astype('uint8'))
    if debug_info is not None:
        pil_image.save(os.path.join(debug_info['debug_pth'], f'check_pil_image_{debug_info["step"]}.png'))       #nps

    # 1. 用 OpenGL 旋轉渲染
    rotated_img = gl_rotator.render(pil_image, theta, phi, angle_scene, center_position=center_position)
    if debug_info is not None:
        rotated_img.save(os.path.join(debug_info['debug_pth'], f'check_rotated_img_{debug_info["step"]}.png'))

    # 2. DONE: crop the text image
    rotated_img = cv2.cvtColor(np.asarray(rotated_img), cv2.COLOR_RGB2BGR)
    
    box_prm = compute_common_bbox(rotated_img)      # return (top, bottom, left, right)
    if box_prm is None: return None
    top, bottom, left, right = box_prm
    rotated_img = crop_images_to_common_bbox(rotated_img, top, bottom, left, right)

    # 3. 貼到全黑底圖對應 bbox
    img_width = rotated_img.width
    img_height = rotated_img.height
    x_min_new = (x_max + x_min - img_width)//2
    y_min_new = (y_max + y_min - img_height)//2
    x_max_new = (x_min_new + img_width + img_width)//2
    y_max_new = (y_min_new + img_height + img_height)//2
    
    canvas.paste(rotated_img, (int(x_min_new), int(y_min_new)))
    blank_img.paste(rotated_img, (int(x_min_new), int(y_min_new)))
    # print("check_canvas")
    # if check_inside:
    #     canvas.save(os.path.join(debug_info['debug_pth'], f'check_canvas_{debug_info["step"]}.png'))
    #     rotated_img.save(os.path.join(debug_info['debug_pth'], f'check_blank_img_{debug_info["step"]}.png'))

    return canvas, rotated_img, blank_img, box_prm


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

def overlay_with_alpha(bg, fg, target, alpha=0.5):
    """
    將 fg 圖（BGR, 沒有 alpha）疊加到 bg 圖上，
    中心對齊到 bg 的 target(x,y)，並在 fg 的非黑（>30）區域使用 alpha 透明度混合。

    參數：
      bg: np.ndarray, 背景圖 (H×W×3) BGR
      fg: np.ndarray, 前景圖 (h×w×3) BGR
      target: tuple(int x, int y)，貼圖中心在背景上的座標
      alpha: float [0.0,1.0]，前景圖的不透明度

    回傳：
      np.ndarray, 同 bg 大小，貼合後的結果圖
    """
    # 1. 確保都是 3 通道 BGR
    if fg.ndim == 2:
        fg = cv2.cvtColor(fg, cv2.COLOR_GRAY2BGR)
    if bg.ndim == 2:
        bg = cv2.cvtColor(bg, cv2.COLOR_GRAY2BGR)

    th, tw = fg.shape[:2]
    tx, ty = target

    # 2. 計算在 bg 上的 ROI 範圍
    x1 = int(tx - tw/2)
    y1 = int(ty - th/2)
    x2, y2 = x1 + tw, y1 + th
    h_bg, w_bg = bg.shape[:2]

    # 裁剪到背景邊界
    x1c, y1c = max(0, x1), max(0, y1)
    x2c, y2c = min(w_bg, x2), min(h_bg, y2)
    if x1c >= x2c or y1c >= y2c:
        return bg

    # 對應到 fg 的區域
    rx1, ry1 = x1c - x1, y1c - y1
    rx2, ry2 = rx1 + (x2c - x1c), ry1 + (y2c - y1c)

    # 3. 擷取 ROI
    roi_bg = bg[y1c:y2c, x1c:x2c].astype(np.float32)
    roi_fg = fg[ry1:ry2, rx1:rx2].astype(np.float32)

    # 4. 產生文字遮罩：前景非黑色視為文字區域
    gray = cv2.cvtColor(roi_fg.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY)
    mask = mask.astype(bool)[..., None]  # shape (h', w', 1)

    # 5. 計算混合結果
    mixed = roi_fg * alpha + roi_bg * (1 - alpha)  # shape (h', w', 3)

    # 6. 用 np.where 進行逐像素選擇
    blended = np.where(mask, mixed, roi_bg)

    # 7. 寫回並轉回 uint8
    bg[y1c:y2c, x1c:x2c] = blended.astype(np.uint8)
    return bg

def to_float(img):
    return img.astype(np.float32) / 255.0      # 0–1

def to_uint8(img_f):
    return np.clip(img_f * 255.0, 0, 255).astype(np.uint8)

def blend_modes(fg_f, bg_f, mode):
    if mode == 'normal':
        out = fg_f
    elif mode == 'multiply':
        out = fg_f * bg_f
    elif mode == 'screen':
        out = 1 - (1 - fg_f) * (1 - bg_f)
    elif mode == 'lighten':
        out = np.maximum(fg_f, bg_f)
    elif mode == 'darken':
        out = np.minimum(fg_f, bg_f)
    elif mode == 'overlay':
        out = np.where(bg_f <= 0.5, 2 * fg_f * bg_f, 1 - 2 * (1 - fg_f) * (1 - bg_f))
    elif mode == 'linear_dodge':      # 加法
        out = np.clip(fg_f + bg_f, 0, 1)
    elif mode == 'linear_burn':       # 反加法
        out = np.clip(fg_f + bg_f - 1, 0, 1)
    elif mode == 'color_dodge':
        out = np.where(fg_f == 1, 1, np.minimum(1, bg_f / (1 - fg_f + 1e-6)))
    elif mode == 'color_burn':
        out = 1 - np.minimum(1, (1 - bg_f) / (fg_f + 1e-6))
    elif mode == 'soft_light':
        out = (1 - 2 * fg_f) * (bg_f ** 2) + 2 * fg_f * bg_f
    elif mode == 'hard_light':
        out = np.where(fg_f <= 0.5, 2 * fg_f * bg_f, 1 - 2 * (1 - fg_f) * (1 - bg_f))
    elif mode == 'vivid_light':
        out = np.where(fg_f <= 0.5,
                       1 - np.minimum(1, (1 - bg_f) / (2 * fg_f + 1e-6)),
                       np.minimum(1, bg_f / (2 * (1 - fg_f) + 1e-6)))
    elif mode == 'linear_light':
        out = np.clip(bg_f + 2 * fg_f - 1, 0, 1)
    elif mode == 'pin_light':
        out = np.where(fg_f <= 0.5, np.minimum(bg_f, 2 * fg_f), np.maximum(bg_f, 2 * (fg_f - 0.5)))
    elif mode == 'difference':
        out = np.abs(bg_f - fg_f)
    elif mode == 'exclusion':
        out = bg_f + fg_f - 2 * bg_f * fg_f
    else:  # default normal
        out = fg_f
    return out


def overlay_with_mask(bg: np.ndarray, fg: np.ndarray, mask_gray: np.ndarray,
                      mode='linear_dodge') -> Image.Image:
    assert bg.shape[:2] == fg.shape[:2] == mask_gray.shape[:2] , f" {bg.shape[:2], fg.shape[:2], mask_gray.shape[:2]}"

    # normalize 前景與背景
    fg_f = fg.astype(np.float32) / 255.0
    bg_f = bg.astype(np.float32) / 255.0

    # 依 mode 計算混合結果（fg 合 bg）
    blend_f = blend_modes(fg_f, bg_f, mode)

    # denormalize
    blended_np = (np.clip(blend_f, 0, 1) * 255).astype(np.uint8)

    # 處理 mask_gray 為 3通道 alpha (0–1)
    if mask_gray.ndim == 2:
        m = (mask_gray.astype(np.float32) / 255.0)
        m = np.repeat(m[..., None], 3, axis=2)
    else:
        m = (mask_gray.astype(np.float32) / 255.0)

    # 根據 mask 做遮罩貼合
    dst = blended_np * m + bg * (1 - m)
    dst = np.clip(dst, 0, 255).astype(np.uint8)

    # 轉成 PIL.Image 回傳
    dst_rgb = cv2.cvtColor(dst, cv2.COLOR_BGR2RGB)
    return Image.fromarray(dst_rgb)

def rect_properties_rel_to_y_axis(
    pts: np.ndarray
) -> Tuple[Tuple[float, float], Tuple[float, float], float, float]:
    """
    给定一个 N×2 数组 pts（矩形顶点），计算：

    返回：( (cx, cy), (w, h), angle_x, angle_y )
        - 矩形中心 (cx, cy)
        - 矩形长宽 (w, h) —— w 一定是较长边
        - angle_x: 相对于水平 x 轴 的旋转角度，逆时针为正 (°)
        - angle_y: 相对于垂直 y 轴 的旋转角度，逆时针为正 (°)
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
    """
    input: (theta, phi, gamma) in degrees
    output: (theta, phi, gamma) in radians
    """
    return (np.deg2rad(theta), np.deg2rad(phi), np.deg2rad(gamma))

def compute_common_bbox(img1, w_threshold=150, b_threshold=15):
    """
    計算圖片中白色文字的bounding box (top, bottom, left, right)
    參數:
      img1: 輸入影像，可以是灰階或是彩色圖像。
      threshold: 判定白色的閾值 (預設150，可依需要調整)
    回傳:
      (top, bottom, left, right) 四個邊界座標，或 None 表示跳過
    """
    try:
        # 若影像為彩色，先轉換為灰階
        if len(img1.shape) > 2:
            img1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)

        # 找出兩張影像中像素值大於 threshold 的座標
        # np.where 回傳 (rows, cols)
        coords1 = np.where(img1 >= w_threshold)
        # coords2 = np.where(img1 <= b_threshold)

        # 檢查是否有找到任何白色像素
        if coords1[0].size == 0:
            print("Skipping image: Not enough white text area")
            return None
        # if coords2[0].size == 0:
        #     print("Skipping image: Not enough black text area")
        #     return None

        # 分別計算每張影像的邊界 (注意：第一個維度為 row, 即 y；第二個為 col, 即 x)
        top1, bottom1 = np.min(coords1[0]), np.max(coords1[0])
        left1, right1 = np.min(coords1[1]), np.max(coords1[1])
        return top1, bottom1, left1, right1

    except Exception as e:
        print(f"Error in compute_common_bbox: {e}")
        return None

def suppress_grays(img, threshold=100):
    """
    過濾所有灰色的像素 變成黑色 threshold 可以更動
    """
    arr = np.array(img)  # (H, W, 3)
    # 找出「全部通道都偏暗」的 pixel
    mask = np.all(arr < threshold, axis=-1)
    arr[mask] = [0, 0, 0]  # 直接設黑
    return Image.fromarray(arr)

# 範例：使用計算出的邊界來裁切圖片
def crop_images_to_common_bbox(img1, top, bottom, left, right):
    cropped1 = img1[top:bottom+1, left:right+1]
    # create black image
    black_img = np.zeros((cropped1.shape[0], cropped1.shape[1], 4), dtype=np.uint8)
    black_img[:, :, 3] = 255
    black_img = Image.fromarray(black_img, mode="RGBA")

    # 保證 cropped1 是 PIL Image
    if isinstance(cropped1, np.ndarray):
        cropped1 = Image.fromarray(cropped1)
    # mode 一致
    if black_img.mode != cropped1.mode:
        cropped1 = cropped1.convert(black_img.mode)
    # 用 4-item box 明確指定貼上的區域
    box = (0, 0, cropped1.width, cropped1.height)
    black_img.paste(cropped1, box)
    # replace transparent part into black
    black_img = black_img.convert("RGB")
    black_img = suppress_grays(black_img, threshold=100)
    return black_img

def get_3d_info_from_normal_map(text_mask_img_rgb, normal_img):
    """
     - input: 
        text_mask_img_rgb: RGB mask image of the text
        normal_img: Normal map image    
     - output:
        normal_img: Normal map image with the text mask applied
    """

    # make text_mask_img_rgb into binary mask
    text_mask_img_rgb_gray = cv2.cvtColor(text_mask_img_rgb, cv2.COLOR_BGR2GRAY)
    _, text_mask_img_rgb_binary = cv2.threshold(text_mask_img_rgb_gray, 15, 255, cv2.THRESH_BINARY)

    # make sure text_mask_img_rgb and normal_img share the same size
    if text_mask_img_rgb_binary.shape != normal_img.shape[:2]:
        raise ValueError("text_mask_img_rgb and normal_img must have the same width and height")

    # apply text_mask_image_binary into normal_img and return
    normal_img = cv2.bitwise_and(normal_img, normal_img, mask=text_mask_img_rgb_binary)
    return normal_img

def check_rect_pts_within_image(image, rect_pts):
    """
    檢查 rect_pts 轉為 int32 後是否都在 image 範圍內，否則拋出 ValueError。
    """
    height, width = image.shape[:2]
    pts = rect_pts.astype(np.int32)
    if np.any(pts[:, 0] < 0) or np.any(pts[:, 0] > width) or \
       np.any(pts[:, 1] < 0) or np.any(pts[:, 1] > height):
        raise ValueError(f"BBox {pts} 超出圖片範圍 (寬: {width}, 高: {height})")
    # Calculate and print average brightness of the source image

def check_rect_size(regions, length):
    size = length**2
    for area, rect_pts, mean_bgr, w, h in regions:
        if area < size:
            return False
    return True

def check_rect_contains_bbox(rect_pts, bbox_text_compact, margin=1):
    """
    檢查 rect_pts 的範圍是否完全包含 bbox_text_compact
    
    Args:
        rect_pts (np.ndarray): 原始區域的四個角點座標 (4, 2)
        bbox_text_compact (np.ndarray): 緊縮文字邊界框的四個角點座標 (4, 2)
        margin (int): 額外的邊距要求，預設5像素
        
    Returns:
        bool: True 如果 rect_pts 完全包含 bbox_text_compact，否則 False
    """
    # 計算 rect_pts 的邊界
    rect_x_min, rect_y_min = rect_pts[:, :2].min(axis=0)
    rect_x_max, rect_y_max = rect_pts[:, :2].max(axis=0)
    
    # 計算 bbox_text_compact 的邊界
    bbox_x_min, bbox_y_min = bbox_text_compact[:, :2].min(axis=0)
    bbox_x_max, bbox_y_max = bbox_text_compact[:, :2].max(axis=0)
    
    # 檢查是否完全包含（加上邊距）
    contains_x = (rect_x_min + margin <= bbox_x_min) and (bbox_x_max <= rect_x_max - margin)
    contains_y = (rect_y_min + margin <= bbox_y_min) and (bbox_y_max <= rect_y_max - margin)
    
    if not (contains_x and contains_y):
        print(f"[WARNING] bbox_text_compact 超出 rect_pts 範圍:")
        print(f"  rect_pts 範圍: x[{rect_x_min:.1f}, {rect_x_max:.1f}], y[{rect_y_min:.1f}, {rect_y_max:.1f}]")
        print(f"  bbox_compact 範圍: x[{bbox_x_min:.1f}, {bbox_x_max:.1f}], y[{bbox_y_min:.1f}, {bbox_y_max:.1f}]")
        return False
    
    return True

if __name__ == "__main__":
    global check_inside
    check_inside = False

    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_data", type=int, default=10)
    parser.add_argument("--check_inside", type=bool, default=False)
    args = parser.parse_args()
    #----------------------------------------------
    # init
    #----------------------------------------------
    num_data:int = args.num_data
    check_inside = args.check_inside
    assert check_inside is False
    num_regions:int = 2
    num_vocabs:str  = 'two' # 'one' or 'two'
    root = Path("/media/ee303/N/Hypersim_de")
    debug = '_debug' if check_inside else ''
    data_root = Path(f"/media/ee303/remote@ee303_1080/Syn3DTxt_scene_{num_vocabs}_words{debug}")
    os.makedirs(data_root, exist_ok=True)
    if not root.is_dir():
        raise RuntimeError(f"{root} 不是一个有效目录！")
    frames = collect_color_frames(root)           # 收集所有 color.jpg 文件
    frames.sort()                                 
    data_img_pth = os.path.join(data_root, "images")
    data_bboxs_pth = os.path.join(data_root, "Bboxs")
    data_normal_mask_pth = os.path.join(data_root, "normal_mask")
    data_binary_mask_pth = os.path.join(data_root, "binary_mask")
    data_normal_pth = os.path.join(data_root, "normals")
    data_meta_pth = os.path.join(data_root, "metadatas")
    data_debug_pth = os.path.join(data_root, "debug")
    build_path(paths=[data_root, data_img_pth, data_bboxs_pth, data_normal_mask_pth, data_binary_mask_pth, data_normal_pth, data_meta_pth, data_debug_pth])
    font_path = "./fonts/english_ttf"
    ttf_list = os.listdir(font_path)
    # read csv for text need to be rendered
    csv_path = f"./GenScene_textset/{num_vocabs}_texts.csv"
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)  # skip header
        txt_list = [row[0] for row in reader]
        # print(txt_list)
    
    # init caption vlm
    if not check_inside: model, tokenizer, generation_config = ini_Model(force_reinit=True)

    rotator = GLImageRotator(width=800, height=600)

    pbar = tqdm(total=num_data, desc="Generating Datasets")
    
    idx_2_save = 0
    idx_2_read = -1
    valid_count = 0
    frame_len = len(frames)

    # Completeness verification
    

    while idx_2_save < num_data or idx_2_read >= frame_len:
        idx_2_read += 1
        # print(f"Processing image {idx_2_read}")
        frame = frames[idx_2_read % frame_len]  
        

    # for idx, frame in tqdm(enumerate(frames[:num_data]),
    #                    total=len(frames[:num_data]),
    #                    desc="Processing frames"):
        src_pth = frame.as_posix()

        normal_path = src_pth.replace("color.jpg", "normal_bump_cam.png")
        normal_img = cv2.imread(normal_path)
        normal_pth = os.path.join(data_normal_pth, str(idx_2_save)+".png")
        depth_path = src_pth.replace("color.jpg", "depth_meters.png")
        depth_img = cv2.imread(depth_path)
        cv2.imwrite(normal_pth, normal_img)
        if check_inside:
            cv2.imwrite(f"{data_debug_pth}/depth.png", depth_img)     #save to depth img


        src_pth = src_pth.replace("geometry", "final")
        src_pth = src_pth.replace("color", "tonemap")
        src_img = cv2.imread(src_pth)
        if check_inside:
            cv2.imwrite(f"{data_debug_pth}/src_img.png", src_img)
        
        # Initialize the mask and bbox image, for the following render
        bbox_out = src_img.copy()
        result_canvas = src_img.copy()
        all_masks = Image.fromarray(np.zeros_like(src_img).astype('uint8'))
        all_masks_real = Image.fromarray(np.zeros_like(src_img).astype('uint8'))
        text_mask_img_real = np.zeros_like(src_img)
        r_3d_mask_all = np.zeros_like(src_img)
        brightness_list = []
        
        text_content_list = []
        font_content_list = []
        angles_list = []
        bbox_list = []
        #------------------------------------------------------
        # get rec box and color(normal bgr)
        #------------------------------------------------------
        debug_info = {"check_inside" : check_inside, "debug_pth": data_debug_pth, "verbose": False, "step":0}
        regions = find_top2_inscribed_rect_and_center_rgb(normal_img, depth_img=depth_img, debug_info=debug_info)

        if not check_rect_size(regions, length=150) or (len(regions) != num_regions):
            continue
        count_for_regions = 0
        temp_bbox_canvas = None
        break_canvas = False
        for area, rect_pts, mean_bgr, w, h in regions:
            debug_info['step'] = count_for_regions
            #------------------------------------------------------
            # get img brightness so the color of the render text better fit the env
            #------------------------------------------------------
            # brightness = calculate_average_brightness(src_pth)
            brightness = calculate_average_brightness_in_rect(src_pth, rect_pts)
            brightness_list.append(brightness)
            #------------------------------------------------------
            # get rec parameters
            #------------------------------------------------------
            input_h, input_w, _ = normal_img.shape
            (center_scene, (w_scene, h_scene), angle_scene, angle_x) = rect_properties_rel_to_y_axis(rect_pts)
            h_scene = int(h_scene)
            w_scene = int(w_scene)
            center_ratio = [center_scene[0]/input_w, center_scene[1]/input_h]
            assert all(0 <= ratio <= 1 for ratio in center_ratio), f"center_ratio: {center_ratio}"

            #------------------------------------------------------
            # calculate 3d rotatated angle
            #------------------------------------------------------
            bgr = np.array(mean_bgr,dtype=float)
            # print('scene bgr', bgr)
            th,ph = rgb_2_spherical.RGB2spherical(bgr, 'bgr')
            # print('scene angel', th, ph)
            angles = {"theta":th,"phi":ph}
            angles_list.append(angles)
            bbox_list.append(rect_pts.tolist())

            #------------------------------------------------------
            # Append Bbox into image
            #------------------------------------------------------
            # check if bbox is outside of the image
            check_rect_pts_within_image(bbox_out, rect_pts)
            
            if check_inside:
                if temp_bbox_canvas is None:
                    temp_bbox_canvas = bbox_out.copy()
                cv2.polylines(temp_bbox_canvas, [rect_pts.reshape(-1,1,2).astype(np.int32)],
                        True, (0,0,255), 2)
                cv2.imwrite(f"{data_debug_pth}/check_bbox_uncompact.png", temp_bbox_canvas)     #save to check bbox

            #------------------------------------------------------
            # Gen first Txt-mask
            #------------------------------------------------------
            random_idx = random.randint(0, len(txt_list)-1)
            text_content_list.append(txt_list[random_idx])

            ttf_idx = random_idx % len(ttf_list)
            font_content_list.append(os.path.join(font_path,ttf_list[ttf_idx]))
            mask_s = create_text_images_ori([txt_list[random_idx]],
                                        os.path.join(font_path,ttf_list[ttf_idx]), 
                                        newline = 0.8) 
            # print(f"len(mask_s): {len(mask_s)}")      #nps
                # kai_done: newline:float = [0.~1.]
            mask_s_bytes = mask_s[0].make_blob(format='PNG')
            nparr_s = np.frombuffer(mask_s_bytes, np.uint8)
            mask_s_cv = cv2.imdecode(nparr_s, cv2.IMREAD_COLOR)
            _, mask_s_cv = cv2.threshold(mask_s_cv, 128, 255, cv2.THRESH_BINARY) # pure binary mask if open kinda ugly
            # cv2.imwrite("check_org_mask.png", mask_s_cv)    #nps

            #------------------------------------------------------
            # 3D rotation using OPENGL
            #------------------------------------------------------
            pil_image = Image.fromarray(cv2.cvtColor(mask_s_cv, cv2.COLOR_BGR2RGB))
            # pil_image.save("check_pil_image.png")     # nps
            if abs(angle_scene)==90:
                angle_scene = -angle_scene
            else: angle_scene=0
            result = rotator.render(pil_image, angles['theta'], angles['phi'], angle_scene, center_position=center_ratio)
            try:
                all_masks, single_mask, single_mask_full, box_prm = render_text_to_mask(canvas = all_masks, 
                                rect_pts = rect_pts,
                                mask_s_cv = mask_s_cv, 
                                gl_rotator = rotator, 
                                theta = angles['theta'], phi = angles['phi'], angle_scene = angle_scene, center_position=center_ratio,
                                debug_info=None)
            except Exception as e:
                print(f"Error in render_text_to_mask: {e}")
                # skip this image
                idx_2_read += 1
                continue
            # result.save("check_3D_rotated_mask.png")    # nps
            if check_inside:
                all_masks.save(f"{data_debug_pth}/check_all_masks.png")   
            r_mask_normal = single_mask.copy()
            if check_inside:
                r_mask_normal.save(f"{data_debug_pth}/check_r_mask_normal_{debug_info['step']}.png")

            #------------------------------------------------------
            # generate color mask according to binary-mask
            #------------------------------------------------------
            
            # _, bgr = spherical2RGB(theta=angles.get("theta", 0), phi=angles.get("phi", 0))
                # bgr for vector representation (text mask)


            #------------------------------------------------------
            # generate color for real img
            #------------------------------------------------------
            hsv = random_hsv_color(v_fixed=brightness)
            # check for brightness
            # print(f"for image {idx_2_save}, brightness: {brightness}")
            hsv_np = np.uint8([[list(hsv)]])      # shape=(1,1,3): transfer in opencv format
            real_bgr = cv2.cvtColor(hsv_np, cv2.COLOR_HSV2BGR)[0,0]
                # real_bgr for real color in the source image
            r_real_mask = replace_white_with_color(single_mask, real_bgr, real = True)
                # r_real_mask for rendered text mask(real color) in the source image

            r_real_mask = Image.fromarray(r_real_mask)
            if check_inside:
                r_real_mask.save(f"{data_debug_pth}/check_real_mask.png")

            
            all_masks_real = paste_img(all_masks_real, rect_pts, r_real_mask)
            if check_inside:
                all_masks_real.save(f"{data_debug_pth}/check_all_masks_real.png")

            temp_masks_real = Image.fromarray(np.zeros_like(src_img).astype('uint8'))
            temp_masks_real = paste_img(temp_masks_real, rect_pts, r_real_mask)
            if check_inside:
                temp_masks_real.save(f"{data_debug_pth}/check_temp_masks_real.png")
            count_for_regions += 1

            #------------------------------------------------------
            # overlay rendered color mask to scene and save it
            #------------------------------------------------------
            """
            blend_mode_list = [
                'normal', 'multiply', 'screen', 'lighten', 'darken', 'overlay', 'linear_dodge',
                'linear_burn', 'color_dodge', 'color_burn', 'soft_light', 'hard_light',
                'vivid_light', 'linear_light', 'pin_light', 'difference', 'exclusion'
            ]
            """
            
            if brightness < 10:
                mode = 'lighten'
            else:
                mode = 'screen'
            result_canvas = overlay_with_mask(np.array(result_canvas), np.array(temp_masks_real), np.array(single_mask_full), mode='screen')
            if check_inside:
                cv2.imwrite(f"{data_debug_pth}/check_temp_result_canvas.png", np.array(result_canvas))
        
            
            #------------------------------------------------------
            # sketch out the bbox compact to the text
            #------------------------------------------------------
            top, bottom, left, right = box_prm
            
            # 計算文字在原圖上的實際位置
            x_min, y_min = rect_pts[:, :2].min(axis=0)
            x_max, y_max = rect_pts[:, :2].max(axis=0)
            
            # 使用 box_prm 計算緊縮文字區域的實際尺寸
            bbox_width = right - left
            bbox_height = bottom - top
            
            # 計算緊縮文字區域在 rect_pts 區域內的偏移
            x_min_new = (x_max + x_min - bbox_width)//2
            y_min_new = (y_max + y_min - bbox_height)//2
            
            # 將 box_prm 座標轉換為原圖絕對座標
            bbox_text_compact = np.array([
                [x_min_new, y_min_new],                     # 左上
                [x_min_new + bbox_width, y_min_new],        # 右上  
                [x_min_new + bbox_width, y_min_new + bbox_height],  # 右下
                [x_min_new, y_min_new + bbox_height]        # 左下
            ])

            # 檢查 rect_pts 是否完全包含 bbox_text_compact
            if not check_rect_contains_bbox(rect_pts, bbox_text_compact):
                print(f"Skipping image {idx_2_read}/[{idx_2_save}]: bbox_text_compact exceeds rect_pts boundary")
                break_canvas = True
                idx_2_read += 1
                break  # 跳出當前 regions 循環，處理下一張圖片

            # bbox_out
            cv2.polylines(bbox_out, [bbox_text_compact.reshape(-1,1,2).astype(np.int32)],
                            True, (0,0,255), 2)  # 用紅色區別於原來的綠色


            if check_inside:
                # transfer PIL Image to Numpy array
                temp_masks_real_np = np.array(temp_masks_real)
                cv2.polylines(temp_masks_real_np, [bbox_text_compact.reshape(-1,1,2).astype(np.int32)],
                            True, (0,0,255), 2)  # 用紅色區別於原來的綠色
                cv2.imwrite(f"{data_debug_pth}/check_bbox_text_compact.png", temp_masks_real_np)     #save to check bbox
        
        if break_canvas:
            continue
        #------------------------------------------------------
        result_PIL = result_canvas
        if check_inside:
            cv2.imwrite(f"{data_debug_pth}/check_result.png", np.array(result_PIL))
        img_pth = os.path.join(data_img_pth, str(idx_2_save)+".png")
        cv2.imwrite(img_pth, np.array(result_PIL))
        #------------------------------------------------------
        # surface normal RGB mask
        #------------------------------------------------------
        if count_for_regions != num_regions:
            continue
        normal_img = Image.fromarray(normal_img)
        normal_np = np.array(normal_img)
        mask_np = np.array(all_masks)

        if mask_np.ndim == 3:
            mask_gray = np.max(mask_np, axis=2)
        else:
            mask_gray = mask_np

        r_3d_mask = normal_np.copy()
        r_3d_mask[mask_gray == 0] = 0
        r_3d_mask = Image.fromarray(r_3d_mask)
        r_3d_mask = cv2.cvtColor(np.array(r_3d_mask), cv2.COLOR_BGR2RGB)

        # if check_inside:
        #     # concate normal_img and r_3d_mask
        #     concated_img = Image.new(mode='RGB', size=(normal_img.width + r_3d_mask.width, normal_img.height))
        #     concated_img.paste(normal_img, (0, 0))
        #     concated_img.paste(r_3d_mask, (normal_img.width, 0))
        #     concated_img.save("check_r_3d_mask.png")
        
        # switch rgb into bgr
        if check_inside:
            cv2.imwrite(f"{data_debug_pth}/check_r_3d_cv2.png", r_3d_mask)
        # r_3d_mask.save("check_r_3d_cv2.png")

        #------------------------------------------------------
        # save the binary mask
        #------------------------------------------------------
        binary_mask_pth = os.path.join(data_binary_mask_pth, str(idx_2_save)+".png")
        all_masks.save(binary_mask_pth)

        #------------------------------------------------------
        # save the 3D mask
        #------------------------------------------------------
        normal_mask_pth = os.path.join(data_normal_mask_pth, str(idx_2_save)+".png")
        r_3d_mask = cv2.cvtColor(r_3d_mask, cv2.COLOR_RGB2BGR)
        cv2.imwrite(normal_mask_pth, r_3d_mask)

        #------------------------------------------------------
        # Generate caption
        #------------------------------------------------------
        # model, tokenizer, generation_config = ini_Model()
        if not check_inside:
            response = Gen_Caption(model, tokenizer, generation_config, text_content_list, img=result_PIL)
        else:
            response = "[Debug] This image features a modern, futuristic setup with a symmetrical arrangement of blue speakers displayed against a vibrant blue wall with tile patterns. The photo is taken from a slight angle, offering a clear view of both the speakers and the foreground furniture. In the foreground is a glass table adorned with electronic equipment and a computer screen displaying visual data.\n\nVisible text in the scene includes \"toot[h]ed camper\" positioned on the floor in the bottom left corner, showcasing a sleek, futuristic font in white with a slight yellow glow. In the bottom right corner, the text \"simon pneumoth[or]rax\" appears, written in a similar modern style but less prominently lit. The floor and tabletops utilize a minimalist design with clean lines, enhancing the high-tech ambiance of the space"
        # print(f"Response: {response}")

        
        # json file for caption and redered text
        #------------------------------------------------------
        metadata = {'text':text_content_list, 
                    'font':font_content_list,
                    '[theta, phi]':angles_list,
                    'hypersim_pth':src_pth,
                    'bbox':bbox_list,
                    'caption':response
                    }
        json_pth = os.path.join(data_meta_pth, str(idx_2_save)+'.json')
        with open(json_pth, "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=4)
            
        #------------------------------------------------------
        # save bbox image
        #------------------------------------------------------
        bbox_pth = os.path.join(data_bboxs_pth, str(idx_2_save)+".png")
        cv2.imwrite(bbox_pth, bbox_out)

        valid_count += 1
        pbar.update(1)
        # if check_inside:
        #     continue
        idx_2_save += 1
        
    rotator.cleanup()
