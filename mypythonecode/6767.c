 #define _CRT_SECURE_NO_WARNINGS
#include <stdio.h>
int main(void)
{
    for (int i = 0;i < 3;i++)
   {
       for (int k = 0;k < 8;k++)
       {
           printf(" ");
       }
       for (int j = 0;j < 3;j++)
       {
           printf("|");
       }
       printf("\n");
   }
    for (int i = 0;i<10;i++)
    {
        for (int k = 0;k <i;k++)
        {
            printf(" ");
        }
        for (int j = 0;j < (2*10)-(2*i+1);j++)
        {
            printf("*");
        }
        printf("\n");
    }
   
}
