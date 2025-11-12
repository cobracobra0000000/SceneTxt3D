import sys
import numpy as np
import cv2
import math
from PIL import Image
import OpenGL.GL as gl
import OpenGL.GLUT as glut
import OpenGL.GLU as glu
# 從 EXT 擴展模塊匯入常量
from OpenGL.GL.EXT.texture_filter_anisotropic import (
    GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT,
    GL_TEXTURE_MAX_ANISOTROPY_EXT,
)

def rotation_matrix(axis, angle_deg):
    """
    Generate a 4x4 homogeneous rotation matrix for rotating around the given axis by angle_deg degrees.
    Axis should be a 3-element iterable (x, y, z).
    """
    angle = np.deg2rad(angle_deg)
    x, y, z = axis
    c = np.cos(angle)
    s = np.sin(angle)
    C = 1 - c
    return np.array([
        [x*x*C + c,   x*y*C - z*s, x*z*C + y*s, 0],
        [y*x*C + z*s, y*y*C + c,   y*z*C - x*s, 0],
        [z*x*C - y*s, z*y*C + x*s, z*z*C + c,   0],
        [0,           0,           0,           1]
    ], dtype=np.float64)


class GLImageRotator:
    """
    Encapsulates an OpenGL context to apply 3D rotations to a 2D image and return the result as a new PIL Image.
    """
    _glut_initialized = False

    def __init__(self, width=800, height=600):
        self.width = width
        self.height = height
        self.tex = gl.glGenTextures(1)
        # Initialize GLUT once
        if not GLImageRotator._glut_initialized:
            glut.glutInit(sys.argv)
            GLImageRotator._glut_initialized = True
        # Create an offscreen window (hidden)
        glut.glutInitDisplayMode(glut.GLUT_DOUBLE | glut.GLUT_RGBA | glut.GLUT_DEPTH | glut.GLUT_MULTISAMPLE)
        gl.glEnable(gl.GL_MULTISAMPLE)      # Kai_done: Add multisampling (MSAA) to reduce jagged edges and improve visual quality
        glut.glutInitWindowSize(self.width, self.height)
        self.window = glut.glutCreateWindow(b"OffscreenRotator")
        try:
            pass
            # glut.glutHideWindow()
        except AttributeError:
            # Some GLUT implementations may not support hiding
            pass
        # Basic OpenGL state
        gl.glEnable(gl.GL_DEPTH_TEST)
        gl.glEnable(gl.GL_MULTISAMPLE)
        gl.glHint(gl.GL_PERSPECTIVE_CORRECTION_HINT, gl.GL_NICEST)
        gl.glClearColor(0.1, 0.1, 0.1, 1.0)

    # def load_texture(self, pil_image):
    #     """
    #     Load a PIL Image into an OpenGL texture.
    #     """
    #     img = pil_image.convert("RGBA").transpose(Image.FLIP_TOP_BOTTOM)
    #     w, h = img.size
    #     data = img.tobytes()
    #     gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 1)
    #     self.tex = gl.glGenTextures(1)
    #     gl.glBindTexture(gl.GL_TEXTURE_2D, self.tex)
    #     gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR)
    #     gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR)
    #     gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGBA, w, h, 0,
    #                     gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, data)
        
    def load_texture(self, pil_image):
        img = pil_image.convert("RGBA").transpose(Image.FLIP_TOP_BOTTOM)
        w, h = img.size

        # 檢查是否為 2 的次方尺寸（POT）
        def is_pot(x): return (x & (x - 1)) == 0

        if not is_pot(w) or not is_pot(h):
            # 調整為最近的大於等於的 2^n 尺寸
            pot_w = 1 << (w - 1).bit_length()
            pot_h = 1 << (h - 1).bit_length()
            # print(f"[Info] Resizing image from ({w}, {h}) to POT ({pot_w}, {pot_h}) for mipmap support.")
            img = img.resize((pot_w, pot_h), Image.BILINEAR)
            w, h = pot_w, pot_h

        data = img.tobytes()

        gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 1)
        if not hasattr(self, 'tex') or self.tex is None:
            self.tex = gl.glGenTextures(1)
        gl.glBindTexture(gl.GL_TEXTURE_2D, self.tex)

        gl.glTexImage2D(
            gl.GL_TEXTURE_2D, 0, gl.GL_RGBA, w, h, 0,
            gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, data
        )

        # 生成 mipmap 並設置過濾器
        gl.glGenerateMipmap(gl.GL_TEXTURE_2D)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR_MIPMAP_LINEAR)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR)

        # 各向異性過濾（可選）
        extensions = gl.glGetString(gl.GL_EXTENSIONS).split()
        if b"GL_EXT_texture_filter_anisotropic" in extensions:
            max_aniso = gl.glGetFloatv(GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT)
            gl.glTexParameterf(gl.GL_TEXTURE_2D, GL_TEXTURE_MAX_ANISOTROPY_EXT, max_aniso)

        # Optional: 設定 wrap mode，避免邊緣 artifacts
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_S, gl.GL_CLAMP_TO_EDGE)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_T, gl.GL_CLAMP_TO_EDGE)

    def render(self, pil_image, angle_x, angle_y, angle_z, center_position):
        """
        Render the given PIL image rotated by angle_x, angle_y, angle_z (degrees) around X, Y, Z axes.
        Returns a new PIL Image (RGB).
        """
        # Load and bind texture
        if pil_image.mode != "RGBA":
            pil_image = pil_image.convert("RGBA")
        self.load_texture(pil_image)
        # Compute world (X & Y) and local (Z) rotations
        world_mat = rotation_matrix((1, 0, 0), angle_x)
        world_mat = rotation_matrix((0, 1, 0), angle_y) @ world_mat
        local_mat = rotation_matrix((0, 0, 1), angle_z)

        # set camera view point
        focal = 8
        fovy = np.deg2rad(22.5)
        h = 2*focal*math.tan(fovy)
        w = h*800/600

        if (center_position[0] <= 0.5) and (center_position[1] <= 0.5):  # section 2
            camera_trans = [(1-center_position[0])*(w/2)-1, (1-center_position[1])*(-h/2)+1]
        elif (center_position[0] > 0.5) and (center_position[1] <= 0.5): # section 1
            camera_trans = [center_position[0]*(-w/2)+1, (1-center_position[1])*(-h/2)+1]
        elif (center_position[0] <= 0.5) and (center_position[1] > 0.5): # section 3
            camera_trans = [(1-center_position[0])*(w/2)-1, center_position[1]*(h/2)-1]
        elif (center_position[0] > 0.5) and (center_position[1] > 0.5): # section 4
            camera_trans = [center_position[0]*(-w/2)+1, center_position[1]*(h/2)-1]
            

        # Setup viewport & projection
        gl.glViewport(0, 0, self.width, self.height)
        gl.glMatrixMode(gl.GL_PROJECTION)
        gl.glLoadIdentity()
        glu.gluPerspective(45.0, self.width / float(self.height), 0.1, 100.0)
        gl.glMatrixMode(gl.GL_MODELVIEW)
        gl.glLoadIdentity()
        glu.gluLookAt(camera_trans[0], camera_trans[1], focal,  
                      camera_trans[0], camera_trans[1], 0,  
                      0, 1, 0)

        # Clear and draw
        gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT)
        gl.glMultMatrixd(world_mat.T)

        gl.glPushMatrix()
        gl.glMultMatrixd(local_mat.T)
        gl.glColor3f(1.0, 1.0, 1.0)
        gl.glEnable(gl.GL_TEXTURE_2D)
        gl.glBindTexture(gl.GL_TEXTURE_2D, self.tex)
        gl.glBegin(gl.GL_QUADS)
        gl.glTexCoord2f(0, 0); gl.glVertex3f(-1, -1, 0)
        gl.glTexCoord2f(1, 0); gl.glVertex3f( 1, -1, 0)
        gl.glTexCoord2f(1, 1); gl.glVertex3f( 1,  1, 0)
        gl.glTexCoord2f(0, 1); gl.glVertex3f(-1,  1, 0)
        gl.glEnd()
        gl.glDisable(gl.GL_TEXTURE_2D)
        gl.glPopMatrix()
        glut.glutSwapBuffers()

        # 确保渲染完成并从后缓冲读取
        gl.glFinish()
        gl.glReadBuffer(gl.GL_BACK)
        gl.glPixelStorei(gl.GL_PACK_ALIGNMENT, 1)

        # Read back pixels
        raw = gl.glReadPixels(0, 0, self.width, self.height, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE)
        img = Image.frombytes("RGBA", (self.width, self.height), raw)
        img = img.transpose(Image.FLIP_TOP_BOTTOM)
        return img.convert("RGB")

    def cleanup(self):
        """
        Destroy the OpenGL window and free resources.
        """
        gl.glBindTexture(gl.GL_TEXTURE_2D, 0)  # Unbind texture
        gl.glDeleteTextures([self.tex])  # Delete texture
        gl.glDisable(gl.GL_TEXTURE_2D)  # Disable texture mapping
        gl.glMatrixMode(gl.GL_MODELVIEW)
        gl.glLoadIdentity()  # Reset modelview matrix
        glut.glutDestroyWindow(self.window)


def rotate_image(pil_image, angle_x, angle_y, angle_z, width=800, height=600, center_position=[0,0]):
    """
    Convenience function: rotate a PIL Image by the specified 3D angles and return the result.

    :param pil_image: PIL.Image.Image to rotate
    :param angle_x: Rotation around X-axis (degrees)
    :param angle_y: Rotation around Y-axis (degrees)
    :param angle_z: Rotation around Z-axis (degrees)
    :param width:  Width of the OpenGL viewport
    :param height: Height of the OpenGL viewport
    :return:        A new PIL.Image.Image (RGB) with the rotated image
    """
    rotator = GLImageRotator(width, height)
    result = rotator.render(pil_image, angle_x, angle_y, angle_z, center_position=center_position)
    rotator.cleanup()
    return result

def compute_bottom_black_line_angle(rotated_img):
    """
    Compute the angle (in degrees) between the bottom black edge of the rotated image and the horizontal axis.
    Positive is counter-clockwise.
    :param rotated_img: PIL.Image.Image (RGB) output from rotate_image
    :return: float angle in degrees
    """
    img = np.array(rotated_img)
    # mask black pixels (image background)
    mask = np.all(img == [0,0,0], axis=-1).astype(np.uint8)
    # detect edges
    edges = cv2.Canny(mask*255, 50, 150)
    # detect line segments
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=50, minLineLength=30, maxLineGap=10)
    if lines is None:
        raise ValueError("No black line detected")
    # select the bottom-most line (highest avg y)
    bottom, max_y = None, -1
    for x1,y1,x2,y2 in lines.reshape(-1,4):
        avg_y = (y1+y2)/2
        if avg_y > max_y:
            max_y = avg_y
            bottom = (x1,y1,x2,y2)
    x1,y1,x2,y2 = bottom
    # compute angle: convert image coords (y down) to standard (y up)
    dy = -(y2 - y1)
    dx = (x2 - x1)
    angle = math.degrees(math.atan2(dy, dx))
    return angle

def compute_black_rect_corners(rotated_img, bg_gray=0.1, approx_eps=0.02):
    """
    找到图中黑色矩形（像素近似 0）在灰色背景（像素近似 bg_gray）下的四个角。
    返回 (top-left, top-right, bottom-left, bottom-right) 四个 (x,y) 点。
    
    :param rotated_img: PIL.Image.Image   或者  np.ndarray (uint8 BGR 或 RGB)
    :param bg_gray: 背景灰度值 (0~1)，默认为 0.1
    :param approx_eps: 近似多边形的精度，取轮廓周长的比例 (0.01~0.05 之间常用)
    """
    # 1. 转成 float 灰度图 [0,1]
    if isinstance(rotated_img, Image.Image):
        arr = np.asarray(rotated_img).astype(np.float32) / 255.0
    else:
        arr = rotated_img.astype(np.float32) / 255.0
    gray = 0.299*arr[...,0] + 0.587*arr[...,1] + 0.114*arr[...,2]
    
    # 2. 二值化：把“几乎黑”的像素当作前景
    thresh = bg_gray / 2
    mask = (gray < thresh).astype(np.uint8) * 255
    
    # 3. 找到最大的外部轮廓
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        raise ValueError("No black region found")
    cnt = max(cnts, key=cv2.contourArea)
    
    # 4. 多边形近似，期望得到 4 个顶点
    peri = cv2.arcLength(cnt, True)
    approx = cv2.approxPolyDP(cnt, approx_eps * peri, True)
    pts = approx.reshape(-1, 2)
    
    # 如果近似后不是 4 点，再退回最小外接矩形
    if pts.shape[0] != 4:
        rect = cv2.minAreaRect(cnt)
        pts = cv2.boxPoints(rect)
    
    # 5. 将这 4 点按“左上、右上、右下、左下”排序
    #    方法：sum 最小 = 左上，sum 最大 = 右下；(x-y) 最大 = 右上，(x-y) 最小 = 左下
    s    = pts.sum(axis=1)
    diff = pts[:,0] - pts[:,1]
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmax(diff)]
    bl = pts[np.argmin(diff)]
    
    # 转成整数坐标
    return (int(tl[0]), int(tl[1])), \
           (int(tr[0]), int(tr[1])), \
           (int(bl[0]), int(bl[1])), \
           (int(br[0]), int(br[1]))



if __name__ == '__main__':
    img2 = Image.open('check_pil_image.png')
    result = rotate_image(img2, 120, 30, 0)
    result.save("try1.jpg")