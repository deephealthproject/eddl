// ==============================================================
// Vitis HLS - High-Level Synthesis from C, C++ and OpenCL v2022.2 (64-bit)
// Tool Version Limit: 2019.12
// Copyright 1986-2022 Xilinx, Inc. All Rights Reserved.
// ==============================================================
// control
// 0x00 : Control signals
//        bit 0  - ap_start (Read/Write/COH)
//        bit 1  - ap_done (Read/COR)
//        bit 2  - ap_idle (Read)
//        bit 3  - ap_ready (Read/COR)
//        bit 7  - auto_restart (Read/Write)
//        bit 9  - interrupt (Read)
//        others - reserved
// 0x04 : Global Interrupt Enable Register
//        bit 0  - Global Interrupt Enable (Read/Write)
//        others - reserved
// 0x08 : IP Interrupt Enable Register (Read/Write)
//        bit 0 - enable ap_done interrupt (Read/Write)
//        bit 1 - enable ap_ready interrupt (Read/Write)
//        others - reserved
// 0x0c : IP Interrupt Status Register (Read/TOW)
//        bit 0 - ap_done (Read/TOW)
//        bit 1 - ap_ready (Read/TOW)
//        others - reserved
// 0x10 : Data signal of master_axi_lp
//        bit 31~0 - master_axi_lp[31:0] (Read/Write)
// 0x14 : Data signal of master_axi_lp
//        bit 31~0 - master_axi_lp[63:32] (Read/Write)
// 0x18 : reserved
// 0x1c : Data signal of master_axi_wb
//        bit 31~0 - master_axi_wb[31:0] (Read/Write)
// 0x20 : Data signal of master_axi_wb
//        bit 31~0 - master_axi_wb[63:32] (Read/Write)
// 0x24 : reserved
// 0x28 : Data signal of output_mem
//        bit 31~0 - output_mem[31:0] (Read/Write)
// 0x2c : Data signal of output_mem
//        bit 31~0 - output_mem[63:32] (Read/Write)
// 0x30 : reserved
// 0x34 : Data signal of img_dim
//        bit 31~0 - img_dim[31:0] (Read/Write)
// 0x38 : reserved
// 0x3c : Data signal of in_ch
//        bit 31~0 - in_ch[31:0] (Read/Write)
// 0x40 : reserved
// 0x44 : Data signal of out_ch
//        bit 31~0 - out_ch[31:0] (Read/Write)
// 0x48 : reserved
// 0x4c : Data signal of pad_vertical
//        bit 31~0 - pad_vertical[31:0] (Read/Write)
// 0x50 : reserved
// 0x54 : Data signal of stride
//        bit 31~0 - stride[31:0] (Read/Write)
// 0x58 : reserved
// 0x5c : Data signal of pad_horizontal
//        bit 31~0 - pad_horizontal[31:0] (Read/Write)
// 0x60 : reserved
// (SC = Self Clear, COR = Clear on Read, TOW = Toggle on Write, COH = Clear on Handshake)

#define XCONV2D_ACCEL_CONTROL_ADDR_AP_CTRL             0x00
#define XCONV2D_ACCEL_CONTROL_ADDR_GIE                 0x04
#define XCONV2D_ACCEL_CONTROL_ADDR_IER                 0x08
#define XCONV2D_ACCEL_CONTROL_ADDR_ISR                 0x0c
#define XCONV2D_ACCEL_CONTROL_ADDR_MASTER_AXI_LP_DATA  0x10
#define XCONV2D_ACCEL_CONTROL_BITS_MASTER_AXI_LP_DATA  64
#define XCONV2D_ACCEL_CONTROL_ADDR_MASTER_AXI_WB_DATA  0x1c
#define XCONV2D_ACCEL_CONTROL_BITS_MASTER_AXI_WB_DATA  64
#define XCONV2D_ACCEL_CONTROL_ADDR_OUTPUT_MEM_DATA     0x28
#define XCONV2D_ACCEL_CONTROL_BITS_OUTPUT_MEM_DATA     64
#define XCONV2D_ACCEL_CONTROL_ADDR_IMG_DIM_DATA        0x34
#define XCONV2D_ACCEL_CONTROL_BITS_IMG_DIM_DATA        32
#define XCONV2D_ACCEL_CONTROL_ADDR_IN_CH_DATA          0x3c
#define XCONV2D_ACCEL_CONTROL_BITS_IN_CH_DATA          32
#define XCONV2D_ACCEL_CONTROL_ADDR_OUT_CH_DATA         0x44
#define XCONV2D_ACCEL_CONTROL_BITS_OUT_CH_DATA         32
#define XCONV2D_ACCEL_CONTROL_ADDR_PAD_VERTICAL_DATA   0x4c
#define XCONV2D_ACCEL_CONTROL_BITS_PAD_VERTICAL_DATA   32
#define XCONV2D_ACCEL_CONTROL_ADDR_STRIDE_DATA         0x54
#define XCONV2D_ACCEL_CONTROL_BITS_STRIDE_DATA         32
#define XCONV2D_ACCEL_CONTROL_ADDR_PAD_HORIZONTAL_DATA 0x5c
#define XCONV2D_ACCEL_CONTROL_BITS_PAD_HORIZONTAL_DATA 32

