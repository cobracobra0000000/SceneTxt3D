import sys
import numpy as np
from PIL import Image
import OpenGL.GL as gl
import OpenGL.GLUT as glut
import OpenGL.GLU as glu

# Global variables
texture = None
image_width = 0
image_height = 0
rotation_x = 0
rotation_y = 0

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
    global rotation_x, rotation_y
    
    gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT)
    gl.glLoadIdentity()
    
    # Position camera
    glu.gluLookAt(0, 0, 5,   # Eye position
                  0, 0, 0,   # Look at point
                  0, 1, 0)   # Up vector
    
    # Rotate the plane
    gl.glRotatef(rotation_x, 1, 0, 0)
    gl.glRotatef(rotation_y, 0, 1, 0)
    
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
    global rotation_x, rotation_y
    
    # Rotate on arrow keys
    if key == glut.GLUT_KEY_UP:
        rotation_x -= 5
    elif key == glut.GLUT_KEY_DOWN:
        rotation_x += 5
    elif key == glut.GLUT_KEY_LEFT:
        rotation_y -= 5
    elif key == glut.GLUT_KEY_RIGHT:
        rotation_y += 5
    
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
    
    # Start main loop
    glut.glutMainLoop()

if __name__ == "__main__":
    main()
