//兄弟这段代码包没有问题
#define _CRT_SECURE_NO_WARNINGS
#include <stdio.h>
#include <stdlib.h>
#include<stdbool.h>
int main(int argc, char* argv[])
{
	int a = 0;
	scanf("%d", &a);
	int s[1000];
	if (a < 2)
	{
		printf("输入数字不能小于1");
	}
	else 
	{
	int count = 0;//用来判断是否为质数
	for (int i = 1;i < a;i++)
	{
		
		if (a % i == 0)//用a取余从1到a的所有数字有余数就说明数字a不是质数
		{
			
			s[count] = i;
			count++;
		}
		
	}
	
	if (count <= 1)//判断count是否大于1
	{
		printf("%d是质数", a);
	}
	else
	{
		printf("%d不是质数以下数字可以整除它\n", a);
		for (int i = 1;i < count;i++)
		{
			printf("%d ", s[i]);
		}
	}
	}
}