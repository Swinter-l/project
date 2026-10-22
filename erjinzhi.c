#define _CRT_SECURE_NO_WARNINGS
#include <stdio.h>
int main()
{
	int s = 0;
	scanf("%d", &s);
	int a = 8;
	int u[8];
	for (int i = 0;i < 8;i++)
	{
		u[i] = s % 2;
		s /= 2;
	}
	for (int i = 8;i > 0;i--)
	{
		if (u[a - 1] != 1)//已6为演示原数字为01100000，后用倒序输出法变成00000110，u[a-1]=原数组最后一个元素。
		{
			a--;//这行代码的意思是从后往前查找元素为1的下标，如果u[a]=1则就不判断直接输出
			
			continue;
		}
		else
		{
			
			printf("%d", u[i - 1]);
		}
	}
}