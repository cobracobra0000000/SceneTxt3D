import sys
import traceback

try:
    from OpenGL.GL import *
    from OpenGL.GLU import *
    from OpenGL.GLUT import *
except ImportError as e:
    print("OpenGL Import Error:", e)
    sys.exit(1)

def get_text_width(text_str):
    return len(text_str) * 8  # Approximate width of characters

def text(x, y, color, text_str):
    try:
        print(f"Attempting to render text at ({x}, {y}): {text_str}")
        glColor3fv(color)
        glWindowPos2f(x, y)
        glutBitmapString(GLUT_BITMAP_TIMES_ROMAN_24, text_str.encode('ascii'))
    except Exception as e:
        print("Text rendering error:", e)
        traceback.print_exc()

def display():
    try:
        print("Entering display function")
        window_width = glutGet(GLUT_WINDOW_WIDTH)
        window_height = glutGet(GLUT_WINDOW_HEIGHT)
        
        print(f"Window dimensions: {window_width}x{window_height}")
        
        text_str = "Hello World!"
        text_width = get_text_width(text_str)
        
        # Calculate center position
        x = max(0, (window_width - text_width) // 2)
        y = window_height // 2

        print(f"Calculated text position: x={x}, y={y}")

        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        text(x, y, (1, 0, 0), text_str)
        glutSwapBuffers()
        glutPostRedisplay()
        print("Display function completed")
    except Exception as e:
        print("Display error:", e)
        traceback.print_exc()

def main():
    try:
        print("Initializing GLUT")
        glutInit(sys.argv)
        glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGBA)
        glutInitWindowSize(400, 200)
        print("Creating window")
        glutCreateWindow(b"OpenGL Window")
        glutDisplayFunc(display)
        print("Entering main loop")
        glutMainLoop()
    except Exception as e:
        print("Main function error:", e)
        traceback.print_exc()

if __name__ == "__main__":
    print("Starting OpenGL script")
    try:
        main()
    except Exception as e:
        print("Unhandled error:", e)
        traceback.print_exc()
    print("Script completed")
