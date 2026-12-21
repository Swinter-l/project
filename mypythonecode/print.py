import turtle
import math
import time

def draw_heart(t):
    """
    使用给定的画笔对象 't' 绘制一个爱心形状。
    这是一个基于数学参数方程的心形公式。
    """
    print("✨ 正在打开绘图窗口，请查看屏幕！ ✨")
    t.penup()       # 抬笔，不留下痕迹
    t.goto(0, -20)  # 将画笔移动到心形的起始低点
    t.pendown()     # 落笔开始画画

    # 设置描边样式和颜色
    t.color("#FF1493", "#FF69B4") # 深粉色 (Crimson) 和亮粉色 (Hot Pink)
    t.pensize(2)             # 设定线条粗细
    t.begin_fill()           # 开始填充区域

    # 使用心形参数方程进行绘图循环
    for angle in range(0, 3601, 7): # 循环角度，步长越小越平滑
        angle_rad = math.radians(angle)
        
        # 心形的数学公式（用于计算曲线上的 (x, y) 坐标）
        x = 16 * (math.sin(angle_rad)**3)
        y = 13 * math.cos(angle_rad) - 5 * math.cos(2 * angle_rad) - 2 * math.cos(3 * angle_rad) - math.cos(4 * angle_rad)

        # 将画笔移动到新的坐标点
        t.goto(x, y)


def run_heart_animation():
    """主函数：设置绘图环境并运行绘制过程"""
    global screen
    screen = turtle.Screen() # 创建屏幕窗口
    screen.title("💖 Python 魔法画心 ❤️")
    screen.bgcolor("black")      # 设置背景为黑色，让爱心更突出

    t = turtle.Turtle()           # 创建绘图工具 (笔)
    t.speed(0)                   # 设置最快速度 (Speed 0)，实现瞬间绘制的流畅感

    # 执行画心函数
    draw_heart(t)
    
    # 保持窗口打开，直到用户关闭它
    print("✅ 爱心绘制完成。请手动关闭弹出的绘图窗口。")
    turtle.done() # 让程序等待直到图形窗口被关闭


# --- 运行代码 ---
if __name__ == "__main__":
    run_heart_animation()

