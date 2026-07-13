int entry(void)
{
  int total = 0;
  {
    int i;
    i = 0;
    int __f_a_3 = i;
    int __f_b_2 = 1;
    int __f_add_and_square_ret_4;
    int __f_s_1 = __f_a_3 + __f_b_2;
    {
      int __f_x_21 = __f_s_1;
      int __f_square_ret_22;
      {
        __f_square_ret_22 = __f_x_21 * __f_x_21;
        goto __f_square_end_23;
      }
      __f_square_end_23:
      ;

      __f_add_and_square_ret_4 = __f_square_ret_22;
      goto __f_add_and_square_end_5;
    }
    __f_add_and_square_end_5:
    ;

    total = total + __f_add_and_square_ret_4;
    i = 1;
    int __f_a_8 = i;
    int __f_b_7 = 1;
    int __f_add_and_square_ret_9;
    int __f_s_6 = __f_a_8 + __f_b_7;
    {
      int __f_x_24 = __f_s_6;
      int __f_square_ret_25;
      {
        __f_square_ret_25 = __f_x_24 * __f_x_24;
        goto __f_square_end_26;
      }
      __f_square_end_26:
      ;

      __f_add_and_square_ret_9 = __f_square_ret_25;
      goto __f_add_and_square_end_10;
    }
    __f_add_and_square_end_10:
    ;

    total = total + __f_add_and_square_ret_9;
    i = 2;
    int __f_a_13 = i;
    int __f_b_12 = 1;
    int __f_add_and_square_ret_14;
    int __f_s_11 = __f_a_13 + __f_b_12;
    {
      int __f_x_27 = __f_s_11;
      int __f_square_ret_28;
      {
        __f_square_ret_28 = __f_x_27 * __f_x_27;
        goto __f_square_end_29;
      }
      __f_square_end_29:
      ;

      __f_add_and_square_ret_14 = __f_square_ret_28;
      goto __f_add_and_square_end_15;
    }
    __f_add_and_square_end_15:
    ;

    total = total + __f_add_and_square_ret_14;
    i = 3;
    int __f_a_18 = i;
    int __f_b_17 = 1;
    int __f_add_and_square_ret_19;
    int __f_s_16 = __f_a_18 + __f_b_17;
    {
      int __f_x_30 = __f_s_16;
      int __f_square_ret_31;
      {
        __f_square_ret_31 = __f_x_30 * __f_x_30;
        goto __f_square_end_32;
      }
      __f_square_end_32:
      ;

      __f_add_and_square_ret_19 = __f_square_ret_31;
      goto __f_add_and_square_end_20;
    }
    __f_add_and_square_end_20:
    ;

    total = total + __f_add_and_square_ret_19;
  }
  return total;
}

