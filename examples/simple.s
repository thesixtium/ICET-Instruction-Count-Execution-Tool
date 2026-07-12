	.file	"simple.c"
 # GNU C17 (MinGW-W64 x86_64-ucrt-posix-seh, built by Brecht Sanders, r8) version 13.2.0 (x86_64-w64-mingw32)
 #	compiled by GNU C version 13.2.0, GMP version 6.3.0, MPFR version 4.2.1, MPC version 1.3.1, isl version isl-0.26-GMP

 # GGC heuristics: --param ggc-min-expand=100 --param ggc-min-heapsize=131072
 # options passed: -mtune=generic -march=x86-64 -O0 -fno-asynchronous-unwind-tables -fno-stack-protector
	.text
	.globl	compute
	.def	compute;	.scl	2;	.type	32;	.endef
compute:
	pushq	%rbp	 #
	movq	%rsp, %rbp	 #,
	subq	$16, %rsp	 #,
	movl	%ecx, 16(%rbp)	 # a, a
	movl	%edx, 24(%rbp)	 # b, b
 # ../examples/simple.c:2:     int c = a + b;
	movl	16(%rbp), %edx	 # a, tmp88
	movl	24(%rbp), %eax	 # b, tmp89
	addl	%edx, %eax	 # tmp88, tmp87
	movl	%eax, -8(%rbp)	 # tmp87, c
 # ../examples/simple.c:3:     int d = c * 2;
	movl	-8(%rbp), %eax	 # c, tmp93
	addl	%eax, %eax	 # tmp92
	movl	%eax, -4(%rbp)	 # tmp92, d
 # ../examples/simple.c:4:     if (d > 10) {
	cmpl	$10, -4(%rbp)	 #, d
	jle	.L2	 #,
 # ../examples/simple.c:5:         d = d - 1;
	subl	$1, -4(%rbp)	 #, d
	jmp	.L3	 #
.L2:
 # ../examples/simple.c:7:         d = d + 1;
	addl	$1, -4(%rbp)	 #, d
.L3:
 # ../examples/simple.c:9:     return d;
	movl	-4(%rbp), %eax	 # d, _8
 # ../examples/simple.c:10: }
	leave	
	ret	
	.ident	"GCC: (MinGW-W64 x86_64-ucrt-posix-seh, built by Brecht Sanders, r8) 13.2.0"
