import cv2
import numpy as np
from typing import Tuple, List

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

def list_axis_aligned_rect(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    """
    使用 NumPy 向量化版本，列出所有 axis-aligned 矩形（高度為 1），
    每一列視為 histogram，尋找最大的 rectangle（在每列上找最大矩形）。
    回傳格式：[(area, x, y, w, h)]，代表一個 (x, y, width, height)
    """
    rows, cols = mask.shape
    heights = np.zeros(cols, dtype=int)
    rects = []

    for i in range(rows):
        # 若 mask[i, j] 為 1，heights[j] += 1，否則設為 0
        heights = (heights + 1) * mask[i]

        stack = []
        for j in range(cols + 1):
            curr_h = heights[j] if j < cols else 0
            while stack and curr_h < heights[stack[-1]]:
                h = heights[stack.pop()]
                w = j if not stack else j - stack[-1] - 1
                x = stack[-1] + 1 if stack else 0
                rects.append((h * w, x, i - h + 1, w, h))
            stack.append(j)

    # 依照面積排序（可視需求保留 top N）
    rects.sort(key=lambda x: x[0], reverse=True)
    return rects


def list_axis_aligned_rect_slow(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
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

    for angle in np.arange(0, 1, angle_step):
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

def non_max_suppression(boxes, scores, overlapThresh=0.5):
    if len(boxes) == 0:
        return []
    boxes = np.array(boxes)
    scores = np.array(scores)
    if boxes.dtype.kind == "i":
        boxes = boxes.astype("float")
    pick = []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    area = (x2 - x1 + 1) * (y2 - y1 + 1)
    idxs = np.argsort(scores)
    while len(idxs) > 0:
        last = len(idxs) - 1
        i = idxs[last]
        pick.append(i)
        xx1 = np.maximum(x1[i], x1[idxs[:last]])
        yy1 = np.maximum(y1[i], y1[idxs[:last]])
        xx2 = np.minimum(x2[i], x2[idxs[:last]])
        yy2 = np.minimum(y2[i], y2[idxs[:last]])
        w = np.maximum(0, xx2 - xx1 + 1)
        h = np.maximum(0, yy2 - yy1 + 1)
        overlap = (w * h) / area[idxs[:last]]
        idxs = np.delete(idxs, np.concatenate(([last], np.where(overlap > overlapThresh)[0])))
    return pick

import numpy as np
import cv2
from typing import List
from concurrent.futures import ThreadPoolExecutor, as_completed

def filter_top_gray_vals(gray, top_k=6):
    hist = np.bincount(gray.flatten())
    top_vals = np.argsort(hist[1:])[::-1][:top_k] + 1  # 排除 0，回補 index
    return top_vals


import numpy as np
try:
    import cupy as cp
    _GPU_OK = cp.cuda.runtime.getDeviceCount() > 0   # 至少有一張卡
except Exception:
    cp = None
    _GPU_OK = False

def process_gray_value(gray_val, gray_img, area_thresh=10):
    # 1. 二值化 + 形態學
    bin_mask = (gray_img == gray_val).astype(np.uint8)
    if np.count_nonzero(bin_mask) < area_thresh:
        return []
    kernel = 2
    bin_mask = cv2.morphologyEx(
        bin_mask, cv2.MORPH_CLOSE, np.ones((kernel, kernel), np.uint8))

    # 2. 連通元件
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        bin_mask, connectivity=8)
    valid = np.where(stats[:, cv2.CC_STAT_AREA] >= area_thresh)[0]
    if len(valid) == 0:
        return []

    # 3. is-in 判斷：GPU 有就用 CuPy，沒有就用 NumPy
    if _GPU_OK:
        mask_all = cp.isin(cp.asarray(labels), cp.asarray(valid)).get()
    else:
        mask_all = np.isin(labels, valid)

    # 4. 拆成單區塊
    regions = []
    for lbl in valid:
        single_mask = (labels == lbl)
        regions.append({
            'area': int(stats[lbl, cv2.CC_STAT_AREA]),
            'gray_val': int(gray_val),
            'mask': single_mask
        })
    return regions



# def find_top_n_same_gray_conn_comp(gray: np.ndarray, num_regions: int = 1) -> List[dict]:
#     """
#     使用多線程找出 num_regions 個最大面積、不同灰階值的連通區域。
#     回傳每個區塊的面積、灰階值、遮罩。
#     """
#     unique_vals = np.unique(gray)
#     all_regions = []

#     with ThreadPoolExecutor() as executor:
#         futures = [executor.submit(process_gray_value, val, gray) for val in unique_vals if val != 0]
#         for fut in as_completed(futures):
#             all_regions.extend(fut.result())

#     all_regions.sort(key=lambda r: r['area'], reverse=True)
#     return all_regions[:num_regions]

def find_top_n_same_gray_conn_comp(
    gray: np.ndarray,
    num_regions: int = 1
) -> List[dict]:
    """
    找出num_regions个“同灰度且连通”的最大区域，
    不同灰度，面积从大到小排序返回。
    返回列表，元素为 {'area', 'gray_val', 'mask'}。
    """
    unique_vals = np.unique(gray)
    top_regions = []
    min_area = float('inf')

    for val in unique_vals:
        bin_mask = (gray == val).astype(np.uint8)
        # 形態學 closing，容忍細線雜訊，讓主體更完整 threshold for closing area
        kernel_size = 1
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_CLOSE, kernel)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            bin_mask, connectivity=8)

        for lbl in range(1, num_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            mask = (labels == lbl)
            # 只保留最大num_regions个区域，灰度不同
            if len(top_regions) < num_regions:
                top_regions.append({'area': area, 'gray_val': int(val), 'mask': mask})
            else:
                # 找面积最小的区域索引
                min_idx = min(range(num_regions), key=lambda i: top_regions[i]['area'])
                if area > top_regions[min_idx]['area']:
                    top_regions[min_idx] = {'area': area, 'gray_val': int(val), 'mask': mask}
    # 排序
    top_regions.sort(key=lambda r: r['area'], reverse=True)
    # print(f"找到 {len(top_regions)} 个区域")  
    # print all the area of the regions
    # for i, reg in enumerate(top_regions):
    #     print(f"Region {i}: area={reg['area']}, gray_val={reg['gray_val']}")
    return top_regions


import cv2
import numpy as np
from shapely.geometry import Polygon
from concurrent.futures import ThreadPoolExecutor, as_completed
import os

def find_num_regions_inscribed_rects_and_centers(
    img, angle_step=1.0, num_regions=1, nms_thresh=0.3
):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    top_regions = find_top_n_same_gray_conn_comp(gray, num_regions)
    all_results = []

    for reg in top_regions:
        mask0 = reg['mask'].astype(np.uint8)
        h, w = mask0.shape
        center = (w / 2.0, h / 2.0)

        # 1. 平行處理所有角度
        angles = np.arange(0, 360, angle_step, dtype=np.float32)
        candidates = []  # 暫存 (area, orig_pts, cy, cx)

        def process_angle(angle):
            # 1.1 旋轉 mask
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            mask_r = cv2.warpAffine(mask0, M, (w, h),
                                    flags=cv2.INTER_NEAREST, borderValue=0)
            # 1.2 找 axis-aligned rects
            rects = list_axis_aligned_rect(mask_r)
            M_inv = cv2.invertAffineTransform(M)
            results = []
            for area, x, y, rw, rh in rects:
                if area <= 75 * 75:
                    continue
                # 1.3 用 transform 計算原始四角點
                pts = np.array([
                    [x,     y    ],
                    [x+rw,  y    ],
                    [x+rw,  y+rh ],
                    [x,     y+rh ]
                ], dtype=np.float32)
                orig_pts = cv2.transform(pts[None, ...], M_inv)[0]  # (4,2)

                # 1.4 計算中心座標，但不立刻取 color
                cx = int(np.clip(orig_pts[:,0].mean(), 0, w-1))
                cy = int(np.clip(orig_pts[:,1].mean(), 0, h-1))
                results.append((area, orig_pts, cy, cx))
            return results

        # 1.5 啟動多線程
        max_workers = min(len(angles), os.cpu_count() or 4)
        with ThreadPoolExecutor(max_workers=max_workers) as exe:
            futures = [exe.submit(process_angle, ang) for ang in angles]
            for fut in as_completed(futures):
                candidates.extend(fut.result())

        if not candidates:
            continue

        # 2. NMS：先排序並取 top-K，再做 AABB + polygon intersect
        K = 200
        candidates.sort(key=lambda x: x[0], reverse=True)
        candidates = candidates[:K]

        selected_polys = []
        selected_aabbs = []
        selected_tmp = []  # 暫存 (area, orig_pts, cy, cx)

        def aabb_overlap(a, b):
            return not (a[2] < b[0] or a[0] > b[2]
                        or a[3] < b[1] or a[1] > b[3])

        for area, orig_pts, cy, cx in candidates:
            if len(selected_tmp) >= num_regions:
                break

            poly = Polygon(orig_pts)
            x_min, y_min = orig_pts.min(axis=0)
            x_max, y_max = orig_pts.max(axis=0)
            this_aabb = (x_min, y_min, x_max, y_max)

            overlap = False
            remove_idxs = []

            for idx, (sel_poly, sel_aabb) in enumerate(zip(selected_polys, selected_aabbs)):
                if aabb_overlap(this_aabb, sel_aabb) and poly.intersects(sel_poly):
                    # 重疊時，比較面積大小
                    if area > selected_tmp[idx][0]:
                        remove_idxs.append(idx)
                    else:
                        overlap = True
                        break

            if not overlap:
                # 移除被替換的舊結果
                for ridx in sorted(remove_idxs, reverse=True):
                    del selected_polys[ridx]
                    del selected_aabbs[ridx]
                    del selected_tmp[ridx]

                selected_polys.append(poly)
                selected_aabbs.append(this_aabb)
                selected_tmp.append((area, orig_pts, cy, cx))

        # 3. 延後取 color，並累積到 all_results
        for area, orig_pts, cy, cx in selected_tmp:
            bgr = img[cy, cx].tolist()
            all_results.append((area, orig_pts, bgr, w, h))

    # 最後一次 global sort，取前 num_regions
    all_results.sort(
        key=lambda x: (x[0], x[3]*x[4] * min(x[3], x[4])**2),
        reverse=True
    )
    return all_results[:num_regions]
