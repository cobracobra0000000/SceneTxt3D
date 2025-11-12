Xvfb :1 -screen 0 1024x768x24 &
export DISPLAY=:1
rm -rf /tmp/.X1-lock
nohup python GenScene_modified.py --num_data=70000 --check_inside=False > nohup.out 2>&1 &
# scalene --html GenScene_modified.py --num_data=70000 --check_inside=False
