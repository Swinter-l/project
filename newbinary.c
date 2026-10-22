#include <stdio.h>
#include <stdlib.h>
int main()
{
	printf("请输入数字\n");
	int s = 0;
	scanf("%d", &s);
	printf("请输入数值占的位数(尽量给大于10的数值)\n");
	int a = 0;
	scanf("%d", &a);
	int* u = (int*)malloc(a * sizeof(int));
	int count = 0;
	if (s == 0)
	{
		printf("请输入大于0的数");
	}
	else
	{ 
	for (int i = 0;i < a;i++)
	{
		u[i] = 0;
	}
	while (s > 0)
	{
		u[count] = s % 2;
		s /= 2;
		count++;
	}
	for (int i = a;i > 0;i--)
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
	free(u);
	u = NULL;
	}
}
