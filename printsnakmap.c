#define _CRT_SECURE_NO_WARNINGS
#include <stdio.h>
#include <stdlib.h>
void  map(int n)
{	
	for (int i = 0;i < n;i++)
	{
		for (int j = 0;j < n;j++)
		{
			if (j == 0 || j == n - 1)//打印第一排与最后一排
			{
				printf("#");
			}

			else {
				if (i == 0 || i == n - 1)//打印第一行与最后一行
				{
					printf("#");

				}
				else
				{

					printf(" ");
				}
			}

		}
		printf("\n");
	}
}
int main(void)
{
	int s = 0;
	scanf("%d", &s);
	map(s);
	return 0;
}