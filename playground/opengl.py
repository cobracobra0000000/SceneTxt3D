import glfw
from OpenGL.GL import *
import glm               # PyGLM
from PIL import Image
import numpy as np

# ---- 1. 初始化 GLFW & OpenGL Context ----
if not glfw.init():
    raise RuntimeError("glfw init failed")
# 設定 OpenGL 3.3 Core Profile
glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
# 建立窗口
win = glfw.create_window(800, 600, "PointCloud Capture", None, None)
if not win:
    glfw.terminate()
    raise RuntimeError("glfw window creation failed")
glfw.make_context_current(win)

# ---- 2. 讀取圖片並生成點雲資料 ----
# img = Image.open("input.png").convert("RGB").transpose(Image.FLIP_TOP_BOTTOM)
img = Image.open("input.png").convert("RGB")
W, H = img.size
# RGB 資料轉 [0,1]
rgb_data = np.array(img).reshape(-1, 3) / 255.0
# 建立 (x,y,z,r,g,b) 陣列
coords = np.zeros((W*H, 6), dtype=np.float32)
idxs = np.indices((H, W)).reshape(2, -1).T  # (j, i)
coords[:, 0] = idxs[:, 1] - W/2.0           # x
coords[:, 1] = H/2.0 - idxs[:, 0]           # y
coords[:, 2] = 0.0                          # z
coords[:, 3:] = rgb_data                   # r,g,b

# ---- 3. 建立 VAO & VBO ----
VAO = glGenVertexArrays(1)
VBO = glGenBuffers(1)
glBindVertexArray(VAO)
glBindBuffer(GL_ARRAY_BUFFER, VBO)
glBufferData(GL_ARRAY_BUFFER, coords.nbytes, coords, GL_STATIC_DRAW)
# 位置屬性 (location = 0)
glEnableVertexAttribArray(0)
glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 6*4, ctypes.c_void_p(0))
# 顏色屬性 (location = 1)
glEnableVertexAttribArray(1)
glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 6*4, ctypes.c_void_p(3*4))
glBindVertexArray(0)

# ---- 4. 編譯著色器 ----
vert_src = """
#version 330 core
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aCol;
out vec3 vCol;
uniform mat4 MVP;
void main(){
    gl_Position = MVP * vec4(aPos,1);
    gl_PointSize = 2.0;
    vCol = aCol;
}
"""
frag_src = """
#version 330 core
in vec3 vCol;
out vec4 FragColor;
void main(){ FragColor = vec4(vCol,1.0); }
"""
def compile_shader(src, typ):
    sh = glCreateShader(typ)
    glShaderSource(sh, src)
    glCompileShader(sh)
    return sh

shader = glCreateProgram()
glAttachShader(shader, compile_shader(vert_src, GL_VERTEX_SHADER))
glAttachShader(shader, compile_shader(frag_src, GL_FRAGMENT_SHADER))
glLinkProgram(shader)

# ---- 5. 計算法向量 N, View & Projection ----
theta, phi = glm.radians(0.0), glm.radians(0.0)
N = glm.normalize(glm.vec3(
    glm.sin(theta)*glm.cos(phi),
    glm.sin(theta)*glm.sin(phi),
    glm.cos(theta)
))
d = max(W, H) * 1.5
eye = N * d
# 處理 Up 向量避免共線
world_up = glm.vec3(0, 0, 1) if abs(N.z) < 0.999 else glm.vec3(0, 1, 0)
view = glm.lookAt(eye, glm.vec3(0), world_up)
proj = glm.perspective(glm.radians(45.0), 800/600, 0.1, 1000.0)
MVP = proj * view * glm.mat4(1.0)
loc_MVP = glGetUniformLocation(shader, "MVP")

# ---- 6. 主渲染迴圈與存檔 ----
glEnable(GL_PROGRAM_POINT_SIZE)
while not glfw.window_should_close(win):
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
    glUseProgram(shader)
    glUniformMatrix4fv(loc_MVP, 1, GL_FALSE, glm.value_ptr(MVP))
    glBindVertexArray(VAO)
    glDrawArrays(GL_POINTS, 0, W*H)
    # 擷取畫面
    width, height = glfw.get_framebuffer_size(win)
    glPixelStorei(GL_PACK_ALIGNMENT, 1)
    pixels = glReadPixels(0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE)
    img_arr = np.frombuffer(pixels, dtype=np.uint8).reshape(height, width, 4)
    img_arr = np.flipud(img_arr)
    Image.fromarray(img_arr, 'RGBA').save('screenshot.png')
    # 顯示與更新
    glfw.swap_buffers(win)
    glfw.poll_events()
    # 按 ESC 離開
    if glfw.get_key(win, glfw.KEY_ESCAPE) == glfw.PRESS:
        break

glfw.terminate()
print("已將畫面存成 screenshot.png")
