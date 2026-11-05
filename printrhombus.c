#define _CRT_SECURE_NO_WARNINGS
#include <stdio.h>
int main(void)
{
	int n = 0;
	scanf("%d", &n);
	int count = 0;
	for (int i = 1;i <= n;i++)
	{
		for (int k = 0;k <n - i;k++)
		{
			printf(" ");
		}
		for (int j = 0;j < 2 * i-1;j++)
		{
			
			if (j != 0 && j != 2 * i - 2/*&&count!=n-1这个也是*/)
			{
             printf(" ");
			}
			else
			{
				printf("*");
			}
		}
		printf("\n");
		//count++;用于补充一个三角形的下边
	}
for (int i = 0;i <= n;i++)
	{
		for (int j = 0;j < i;j++)
		{
			printf(" ");
		}
		for (int k = 0;k < 2 * n - 2 * i-1;k++)
		{
			if (k != 0 && k != 2 * n - 2 * i - 2)
			{
				printf(" ");
			}
			else
			{
				printf("*");
			}
		}

		printf("\n");
	}
	return 0;
}