import sys
import numpy as np
from PIL import Image
import OpenGL.GL as gl
import OpenGL.GLUT as glut
import OpenGL.GLU as glu
from numpy import matrix
from math import cos,sin

# Global variables
texture = None
image_width = 0
image_height = 0
rotation_x = 0
rotation_y = 0
axis_angle = 0.0

def rot_arb(an, x,y,z):
    c=cos(an)
    s=sin(an)
    t=1-c
    modelview = (modelview * np.mat([
        t*x*x+c,    t*x*y-s*z,  t*x*z+s*y,  0,
        t*x*y+s*z,  t*y*y+c,    t*y*z-s*x,  0,
        t*x*z-s*y,  t*y*z+s*x,  t*z*z+c,    0,
        0,  0,  0,  1,
    ]).reshape(4,4))

def load_texture(filename):
    global texture, image_width, image_height
    
    # Open the image
    img = Image.open(filename)
    img_data = img.convert("RGBA").tobytes()
    image_width, image_height = img.size

    # Create texture
    texture = gl.glGenTextures(1)
    gl.glBindTexture(gl.GL_TEXTURE_2D, texture)
    
    # Set texture parameters
    gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR)
    gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR)
    
    # Upload texture data
    gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGBA, image_width, image_height, 
                    0, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, img_data)

def display():
    global rotation_x, rotation_y, axis_angle
    
    gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT)
    gl.glLoadIdentity()
    
    # Position camera
    glu.gluLookAt(0, 0, 10,   # Eye position
                  0, 0, 0,   # Look at point
                  0, 1, 0)   # Up vector
    
    # Rotate the plane
    gl.glRotatef(rotation_x, 1, 0, 0)
    gl.glRotatef(rotation_y, 0, 1, 0)

    # 从模型视图矩阵提取正确的 +Z 轴（平面法向量）
    mv_flat = gl.glGetDoublev(gl.GL_MODELVIEW_MATRIX)
    mv = np.array(mv_flat, dtype=np.float64).reshape((4, 4), order='F')


    axis_n = mv[:3, 2]
    norm = np.linalg.norm(axis_n)
    if norm > 1e-6:
        axis_n /= norm
    print("normal vector: ", axis_n)

    # 绕法向量旋转平面纹理
    gl.glRotatef(axis_angle, axis_n[0], axis_n[1], axis_n[2])

    # 确保白色调制，贴图色彩不被更改
    gl.glColor3f(1.0, 1.0, 1.0)
    
    # Enable texturing
    gl.glEnable(gl.GL_TEXTURE_2D)
    gl.glBindTexture(gl.GL_TEXTURE_2D, texture)
    
    # Draw textured plane
    gl.glBegin(gl.GL_QUADS)
    gl.glTexCoord2f(0, 0); gl.glVertex3f(-1, -1, 0)
    gl.glTexCoord2f(1, 0); gl.glVertex3f( 1, -1, 0)
    gl.glTexCoord2f(1, 1); gl.glVertex3f( 1,  1, 0)
    gl.glTexCoord2f(0, 1); gl.glVertex3f(-1,  1, 0)
    gl.glEnd()
    
    gl.glDisable(gl.GL_TEXTURE_2D)
    
    glut.glutSwapBuffers()

def keyboard(key, x, y):
    global rotation_x, rotation_y, axis_angle
    
    # Rotate on arrow keys
    if key == glut.GLUT_KEY_UP:
        rotation_x -= 5
    elif key == glut.GLUT_KEY_DOWN:
        rotation_x += 5
    elif key == glut.GLUT_KEY_LEFT:
        rotation_y -= 5
    elif key == glut.GLUT_KEY_RIGHT:
        rotation_y += 5
    elif key == b'a':
        axis_angle += 5
    elif key == b'd':
        axis_angle -= 5
    glut.glutPostRedisplay()
    

def reshape(width, height):
    gl.glViewport(0, 0, width, height)
    gl.glMatrixMode(gl.GL_PROJECTION)
    gl.glLoadIdentity()
    glu.gluPerspective(45, width/height, 0.1, 100.0)
    gl.glMatrixMode(gl.GL_MODELVIEW)

def main():
    # Initialize GLUT
    glut.glutInit(sys.argv)
    glut.glutInitDisplayMode(glut.GLUT_DOUBLE | glut.GLUT_RGB | glut.GLUT_DEPTH)
    glut.glutInitWindowSize(800, 600)
    glut.glutCreateWindow(b"Image as 3D Plane")
    
    # Enable depth and set clear color
    gl.glEnable(gl.GL_DEPTH_TEST)
    gl.glClearColor(0.2, 0.2, 0.2, 1.0)
    
    # Load texture from an image (replace with your image path)
    load_texture('input.png')
    
    # Register callbacks
    glut.glutDisplayFunc(display)
    glut.glutReshapeFunc(reshape)
    glut.glutSpecialFunc(keyboard)
    glut.glutKeyboardFunc(keyboard)

    # Start main loop
    glut.glutMainLoop()

if __name__ == "__main__":
    main()
