import sys
import numpy as np
import cv2 as cv
from PIL import Image
import OpenGL.GL as gl
import OpenGL.GLUT as glut
import OpenGL.GLU as glu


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
        # Initialize GLUT once
        if not GLImageRotator._glut_initialized:
            glut.glutInit(sys.argv)
            GLImageRotator._glut_initialized = True
        # Create an offscreen window (hidden)
        glut.glutInitDisplayMode(glut.GLUT_DOUBLE | glut.GLUT_RGBA | glut.GLUT_DEPTH)
        glut.glutInitWindowSize(self.width, self.height)
        self.window = glut.glutCreateWindow(b"OffscreenRotator")
        try:
            glut.glutHideWindow()
        except AttributeError:
            # Some GLUT implementations may not support hiding
            pass
        # Basic OpenGL state
        gl.glEnable(gl.GL_DEPTH_TEST)
        gl.glClearColor(0.2, 0.2, 0.2, 1.0)

    def load_texture(self, pil_image):
        """
        Load a PIL Image into an OpenGL texture.
        """
        img = pil_image.convert("RGBA").transpose(Image.FLIP_TOP_BOTTOM)
        w, h = img.size
        data = img.tobytes()
        gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 1)
        self.tex = gl.glGenTextures(1)
        gl.glBindTexture(gl.GL_TEXTURE_2D, self.tex)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR)
        gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGBA, w, h, 0,
                        gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, data)

    def render(self, pil_image, angle_x, angle_y, angle_z):
        """
        Render the given PIL image rotated by angle_x, angle_y, angle_z (degrees) around X, Y, Z axes.
        Returns a new PIL Image (RGB).
        """
        # Load and bind texture
        self.load_texture(pil_image)
        # Compute world (X & Y) and local (Z) rotations
        world_mat = rotation_matrix((1, 0, 0), angle_x)
        world_mat = rotation_matrix((0, 1, 0), angle_y) @ world_mat
        local_mat = rotation_matrix((0, 0, 1), angle_z)

        # Setup viewport & projection
        gl.glViewport(0, 0, self.width, self.height)
        gl.glMatrixMode(gl.GL_PROJECTION)
        gl.glLoadIdentity()
        glu.gluPerspective(45.0, self.width / float(self.height), 0.1, 100.0)
        gl.glMatrixMode(gl.GL_MODELVIEW)
        gl.glLoadIdentity()
        glu.gluLookAt(0, 0, 10,  0, 0, 0,  0, 1, 0)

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

        # Read back pixels
        raw = gl.glReadPixels(0, 0, self.width, self.height, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE)
        img = Image.frombytes("RGBA", (self.width, self.height), raw)
        img = img.transpose(Image.FLIP_TOP_BOTTOM)
        return img.convert("RGB")

    def cleanup(self):
        """
        Destroy the OpenGL window and free resources.
        """
        glut.glutDestroyWindow(self.window)


def rotate_image(pil_image, angle_x, angle_y, angle_z, width=800, height=600):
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
    result = rotator.render(pil_image, angle_x, angle_y, angle_z)
    rotator.cleanup()
    return result

if __name__ == '__main__':
    img = cv.imread('input.png')
    img2 = Image.open('input.png')

    result = rotate_image(img2, 0, 30, 90)
    # cv.imwrite('try1.png', result)
    result.save("try1.jpg")