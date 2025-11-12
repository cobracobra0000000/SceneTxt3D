import sys, math
import numpy as np
from PIL import Image
import OpenGL.GL as gl
import OpenGL.GLUT as glut
import OpenGL.GLU as glu

# ————————————————
# 全局状态
# ————————————————
texture = None

# 维护两套旋转矩阵：世界 & 局部
world_mat = np.eye(4, dtype=np.float64)
local_mat = np.eye(4, dtype=np.float64)


# ————————————————
# 辅助：生成 4×4 同质旋转矩阵
# ————————————————
def rotation_matrix(axis, angle_deg):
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


# ————————————————
# 载入贴图
# ————————————————
def load_texture(path):
    global texture
    img = Image.open(path).convert("RGBA").transpose(Image.FLIP_TOP_BOTTOM)
    w, h = img.size
    data = img.tobytes()
    gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 1)
    texture = gl.glGenTextures(1)
    gl.glBindTexture(gl.GL_TEXTURE_2D, texture)
    gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR)
    gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR)
    gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGBA, w, h, 0,
                    gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, data)


# ————————————————
# 箭头键：更新 world_mat（世界 X/Y 旋转）
# ————————————————
def special_keys(key, x, y):
    global world_mat
    X = np.array([1,0,0],dtype=np.float64)
    Y = np.array([0,1,0],dtype=np.float64)
    if key == glut.GLUT_KEY_UP:
        world_mat = rotation_matrix(X, +5) @ world_mat
    elif key == glut.GLUT_KEY_DOWN:
        world_mat = rotation_matrix(X, -5) @ world_mat
    elif key == glut.GLUT_KEY_LEFT:
        world_mat = rotation_matrix(Y, +5) @ world_mat
    elif key == glut.GLUT_KEY_RIGHT:
        world_mat = rotation_matrix(Y, -5) @ world_mat
    glut.glutPostRedisplay()


# ————————————————
# 普通键 a/d：更新 local_mat（局部 Z 轴 2D 旋转）
# ————————————————
def keyboard(key, x, y):
    global local_mat
    Z = np.array([0,0,1],dtype=np.float64)
    if key == b'a':
        local_mat = rotation_matrix(Z, +5) @ local_mat
    elif key == b'd':
        local_mat = rotation_matrix(Z, -5) @ local_mat
    glut.glutPostRedisplay()


# ————————————————
# 绘制回调
# ————————————————
def display():
    global world_mat, local_mat, texture

    # 清屏 & 切 MODELVIEW
    gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT)
    gl.glMatrixMode(gl.GL_MODELVIEW)
    gl.glLoadIdentity()

    # 设置相机
    fovy = np.deg2rad(22.5)
    h = 2*15*math.tan(fovy)
    w = h*800/600
    glu.gluLookAt((-w/2), (h/2), 15,
                  (-w/2), (h/2), 0, 
                  0, 1, 0)
    # glu.gluLookAt(0.916504*(-w/2),0.564*(h/2)-ratio_h,15,  0.916504*(-w/2),0.564*(h/2)-ratio_h,0,  0,1,0)

    # (1) 世界旋转
    gl.glMultMatrixd(world_mat.T)

    # (2) 局部旋转 + 绘制
    gl.glPushMatrix()
    gl.glMultMatrixd(local_mat.T)

    gl.glColor3f(1,1,1)
    gl.glEnable(gl.GL_TEXTURE_2D)
    gl.glBindTexture(gl.GL_TEXTURE_2D, texture)
    gl.glBegin(gl.GL_QUADS)
    gl.glTexCoord2f(0,0); gl.glVertex3f(-1,-1,0)
    gl.glTexCoord2f(1,0); gl.glVertex3f( 1,-1,0)
    gl.glTexCoord2f(1,1); gl.glVertex3f( 1, 1,0)
    gl.glTexCoord2f(0,1); gl.glVertex3f(-1, 1,0)
    gl.glEnd()
    gl.glDisable(gl.GL_TEXTURE_2D)

    gl.glPopMatrix()

    glut.glutSwapBuffers()


# ————————————————
# 窗口调整
# ————————————————
def reshape(w, h):
    gl.glViewport(0,0,w,h)
    gl.glMatrixMode(gl.GL_PROJECTION)
    gl.glLoadIdentity()
    glu.gluPerspective(45, w/float(h), 0.1, 100.0)
    gl.glMatrixMode(gl.GL_MODELVIEW)


# ————————————————
# 主入口
# ————————————————
def main():
    glut.glutInit(sys.argv)
    glut.glutInitDisplayMode(glut.GLUT_DOUBLE | glut.GLUT_RGB | glut.GLUT_DEPTH)
    glut.glutInitWindowSize(800,600)
    glut.glutCreateWindow(b"Separate World/Local Rotations")

    gl.glEnable(gl.GL_DEPTH_TEST)
    gl.glClearColor(0.2,0.2,0.2,1)

    load_texture('input.png')
    glut.glutDisplayFunc(display)
    glut.glutReshapeFunc(reshape)
    glut.glutSpecialFunc(special_keys)
    glut.glutKeyboardFunc(keyboard)
    glut.glutMainLoop()


if __name__ == '__main__':
    main()
