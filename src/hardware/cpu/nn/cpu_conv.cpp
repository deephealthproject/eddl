/*
* EDDL Library - European Distributed Deep Learning Library.
* Version: 1.1
* copyright (c) 2022, Universitat Politècnica de València (UPV), PRHLT Research Centre
* Date: March 2022
* Author: PRHLT Research Centre, UPV, (rparedes@prhlt.upv.es), (jon@prhlt.upv.es)
* All rights reserved
*/

#include <cstdio>      /* printf, scanf, NULL */
#include <cstdlib>     /* malloc, free, rand */
#include <iostream>
#include <sys/time.h>

#include "eddl/hardware/cpu/nn/cpu_tensor_nn.h"
#include "eddl/hardware/cpu/cpu_tensor.h"

extern "C" {
  #include "eddl/libubuf/libubuf.h"
  #include "eddl/xconv/xconv2d_accel.h"
}

#define WRITE_TENSORS_TO_FILE

#ifdef WRITE_TENSORS_TO_FILE
int id_write_output = 0;
#endif

#define VERBOSE 0

/* ------------------------------------------------------------------ */
/* Hardware-layout constants (not layer-dependent)                    */
/* ------------------------------------------------------------------ */
#define FLOATS_PER_BEAT   16
#define BEAT_BYTES        64
#define KERNEL            3

/* ------------------------------------------------------------------ */
/* Beat pack/unpack helpers                                           */
/* ------------------------------------------------------------------ */
static inline void pack_float(uint8_t *beat, int slot, float val) {
    uint32_t bits;
    memcpy(&bits, &val, 4);
    memcpy(beat + slot * 4, &bits, 4);
}

static inline float unpack_float(const uint8_t *beat, int slot) {
    uint32_t bits; float val;
    memcpy(&bits, beat + slot * 4, 4);
    memcpy(&val, &bits, 4);
    return val;
}

/* ------------------------------------------------------------------ */
/* CPU reference conv2d (matches the accelerator's stride semantics)  */
/*   ir = orr*stride + kr - pad_v, jc = occ*stride + kc - pad_h       */
/*   valid iff 0 <= ir < img_dim and 0 <= jc < img_dim                */
/*                                                                    */
/*   weights layout: [oc][ic][kr][kc]  (out_ch*in_ch*9 floats)        */
/*   bias    layout: [oc]              (out_ch floats)                */
/* ------------------------------------------------------------------ */
static float ref_conv_pixel(const float *img, const float *weights,
                            const float *bias, int oc, int orr, int occ,
                            int img_dim, int in_ch,
                            int pad_vertical, int pad_horizontal,
                            int stride) {
    float acc = bias[oc];
    for (int ic = 0; ic < in_ch; ic++) {
        for (int kr = 0; kr < KERNEL; kr++) {
            for (int kc = 0; kc < KERNEL; kc++) {
                int ir = orr * stride + kr - pad_vertical;
                int jc = occ * stride + kc - pad_horizontal;
                float px = 0.0f;
                if (ir >= 0 && ir < img_dim && jc >= 0 && jc < img_dim)
                    px = img[((size_t)ic * img_dim + ir) * img_dim + jc];
                float w = weights[(((size_t)oc * in_ch + ic) * KERNEL + kr) * KERNEL + kc];
                acc += px * w;
            }
        }
    }
    return acc;
}

float get_pixel(int b,int px,int py,int pz,ConvolDescriptor *D,int isize,int irsize) {

  if (VERBOSE)
    cout<<"pixel: "<<pz<<" "<<py<<" "<<px<<endl;
  //getchar();
  
  // Check boundaries of the window
  if (px<0) return 0.0;
  if (py<0) return 0.0;
  if (px>=D->ic) return 0.0;
  if (py>=D->ir) return 0.0;

  // Compute address from indices (row-major)
  unsigned int address = (b*isize) + (pz*irsize) + (py*D->ic) + px;
  return D->I->ptr[address];
}

void add_pixel(int b,int px,int py,int pz,ConvolDescriptor *D,int isize,int irsize,float val) {
  // Check boundaries of the window
  if (px<0) return;
  if (py<0) return;
  if (px>=D->ic) return;
  if (py>=D->ir) return;

  // Compute address from indices (row-major)
  unsigned int address = (b*isize) + (pz*irsize) + (py*D->ic) + px;
  D->ID->ptr[address]+=val;
}


void im2col(int b,ConvolDescriptor *D,float *ptrI,int col2im)
{
  _profile(_CPU_IM2COL, 0);
  int i,j,k;
  int pz,py,px,y,x;
  int ksize=D->kr*D->kc;
  int kr2=D->kr/2;
  int kc2=D->kc/2;

  if (kc2==0) kc2=-1;

  int orsize=D->r*D->c;

  int isize=D->ir*D->ic*D->iz;
  int irsize=D->ir*D->ic;

  k=0;
  py=-D->padrt;
  px=-D->padcl;

  for(j=0;j<D->matI.rows();j++) {
    k=j;

    if (VERBOSE){
    cout<<"======================"<<endl;
    cout<<j<<" "<<j/D->c<<" "<<j%D->c<<endl;
    cout<<"======================"<<endl;
    }
    if ((j!=0)&&((j%D->c)==0)) {
       if (VERBOSE) cout<<"change row"<<endl; 
      px=-D->padcl;
      py+=D->sr;
    }

    
    for(i=0;i<D->matI.cols();i++,k+=orsize) {
      pz=i/ksize;
      y=py+(i%ksize)/D->kc;
      x=px+(i%D->kc);

      if(col2im)
      add_pixel(b,x,y,pz,D,isize,irsize,ptrI[k]);
      else
      ptrI[k]=get_pixel(b,x,y,pz,D,isize,irsize);

    }
    px+=D->sc;
  if (VERBOSE)    getchar();
  }
    _profile(_CPU_IM2COL, 1);

    if (VERBOSE){
    getchar();
    for(int i=0;i<100;i++) cout<<ptrI[i]<<" ";

    getchar();
    }
}

void cpu_im2col_conv2D(ConvolDescriptor *D)
{
  _profile(_CPU_CONV2D, 0);
  //printf("CONV: input data : "); _profile_cpu_tensor(D->I);
  //printf("          filter : "); _profile_cpu_tensor(D->K);
  //printf("            bias : "); _profile_cpu_tensor(D->bias);

   int osize=D->z*D->r*D->c;
  int isize=D->r*D->c*D->kc*D->kr*D->kz;//r*c,kr*kc*kz

  float *ptrO=D->O->ptr;
  float *ptrI=D->ptrI;

  // obtenemos el ratio de similitud
  int batch_size   = D->I->shape[0];     // batch size
  float *I         = D->I->ptr;    // input activations
  int Irows        = D->I->shape[2];     // rows of input image
  int Icols        = D->I->shape[3];     // cols of input image
  int Ichannels    = D->I->shape[1];     // input channels
  unsigned int addr = 0;
  float v_ant;
  int eq = 0;
  int non_eq = 0;
  int eq_zero = 0;
  float max_dif = 0.f;
  float min = 9999.f;
  float max = -9999.f;
  #define MAX_SB 500000
  float sb_value[MAX_SB];
  int sb_valid[MAX_SB];
  int sb_num[MAX_SB];

// conv2D parameters
  int Krows        = D->kr;              // kernel rows
  int Kcols        = D->kc;              // kernel cols
  int Ochannels    = D->O->shape[1];     // output channels

  //cpu_print_data(D, Kcols, Krows, Ichannels, Ochannels, Icols, Irows);

  /*for (int n=0; n<MAX_SB; n++) {
    sb_valid[n] = 0;
  }
  
  for (int b=0;b<batch_size;b++) {
    for (int i=0; i<Ichannels; i++) {
      for (int r=0; r<Irows; r++) {
       for (int c=0; c<Icols; c++) {*/
          // score board
          /*int n;
          for (n=0; n<MAX_SB; n++) {
            if (sb_valid[n] == 0) break;
            if (sb_valid[n] && (sb_value[n] == I[addr])) {
              sb_num[n]++;
              break;
            }
          }
          if (n == MAX_SB) {
            printf("Error, too few SB entries\n"); exit(1);
          }
          if (!sb_valid[n]) {
            sb_valid[n] = 1;
            sb_value[n] = I[addr];
            sb_num[n] = 1;
            printf("allocating entry %d for value %f\n", n, I[addr]);
          }*/
          //
  /*        if (I[addr] == 0.f) eq_zero++;
          if (I[addr] < min) min = I[addr];
          if (I[addr] > max) max = I[addr];
          if (addr==0) {
            v_ant = I[addr];
            non_eq++;
            addr++;
          } else {
            if (fabs(v_ant - I[addr]) <= max_dif) {
              eq++;
            } else {
              non_eq++;
              //printf("%f %f\n", v_ant, I[addr]);
            }
            v_ant = I[addr];
            addr++;
          }
        }
      }
    }
  }
  int pixels = eq + non_eq;
  printf("\nSimilarity: equal to previous %9d, non_equal to previous %9d (%6.2f savings), zeroes %9d (%6.2f of total), min value %9f, max value %9f\n", eq, non_eq, 100.0f * (float)eq/(float)(pixels), eq_zero, 100.0f * (float)eq_zero/(float)(pixels), min, max);
  printf("Scoreboard: ");
  for (int n=0; n<MAX_SB; n++) {
    if (sb_valid[n] == 0) break;
    printf("value %f, num %d\n", sb_value[n], sb_num[n]);
  }*/
   
  // Map memory to Eigen
  Eigen::Map<Eigen::MatrixXf> matK=Eigen::Map<Eigen::MatrixXf>(D->K->ptr, D->kr * D->kc * D->kz, D->nk);

  #pragma omp parallel for
  for(int b=0;b<D->I->shape[0];b++){

    float *ptrO=D->O->ptr+(b*osize);
    float *ptrI=D->ptrI+(b*isize);

    Eigen::Map<Eigen::MatrixXf> matI=Eigen::Map<Eigen::MatrixXf>(ptrI,D->r*D->c,D->kz*D->kr*D->kc);
    Eigen::Map<Eigen::MatrixXf> matO=Eigen::Map<Eigen::MatrixXf>(ptrO,D->r*D->c,D->z);

    im2col(b,D,ptrI,0);

    matO=matI*matK;
  }// batch
    _profile(_CPU_CONV2D, 1);
}

void cpu_im2col_conv2D_grad(ConvolDescriptor *D)
{
  _profile(_CPU_CONV2D_GRAD, 0);
  //return;
  int osize=D->z*D->r*D->c;
  int isize=D->r*D->c*D->kc*D->kr*D->kz;//r*c,kr*kc*kz


  // Map memory to Eigen
  Eigen::Map<Eigen::MatrixXf> matgK=Eigen::Map<Eigen::MatrixXf>(D->gK->ptr, D->kr * D->kc * D->kz, D->nk);

  //#pragma omp parallel for
  for(int b=0;b<D->I->shape[0];b++){

    float *ptrD=D->D->ptr+(b*osize);
    float *ptrI=D->ptrI+(b*isize);

    Eigen::Map<Eigen::MatrixXf> matI=Eigen::Map<Eigen::MatrixXf>(ptrI,D->r*D->c,D->kz*D->kr*D->kc);
    Eigen::Map<Eigen::MatrixXf> matD=Eigen::Map<Eigen::MatrixXf>(ptrD,D->r*D->c,D->z);

    matgK+=matI.transpose()*matD;
  }// batch
    _profile(_CPU_CONV2D_GRAD, 1);
}

void cpu_im2col_conv2D_back(ConvolDescriptor *D)
{
  _profile(_CPU_CONV2D_BACK, 0);
  int osize=D->z*D->r*D->c;
  int isize=D->r*D->c*D->kc*D->kr*D->kz;//r*c,kr*kc*kz

  float *ptrD=D->D->ptr;
  float *ptrI=D->ptrI;

  // Map memory to Eigen
  Eigen::Map<Eigen::MatrixXf> matK=Eigen::Map<Eigen::MatrixXf>(D->K->ptr, D->kr * D->kc * D->kz, D->nk);

  #pragma omp parallel for
  for(int b=0;b<D->I->shape[0];b++){

    float *ptrD=D->D->ptr+(b*osize);
    float *ptrI=D->ptrI+(b*isize);

    Eigen::Map<Eigen::MatrixXf> matI=Eigen::Map<Eigen::MatrixXf>(ptrI,D->r*D->c,D->kz*D->kr*D->kc);
    Eigen::Map<Eigen::MatrixXf> matD=Eigen::Map<Eigen::MatrixXf>(ptrD,D->r*D->c,D->z);

    matI=matD*matK.transpose();

    im2col(b,D,ptrI,1);

  }// batch
    _profile(_CPU_CONV2D_BACK, 1);
}

void cpu_low_mem_conv3D(int batch_size,
        int channels, int image_depth, int image_rows, int image_cols, const float *image,
        int num_kernels, int kernel_depth, int kernel_rows, int kernel_cols, const float *kernel,
        int out_depth, int out_rows, int out_cols, float *output,
        int pad_depth, int pad_row, int pad_col,
        int stride_depth, int stride_rows, int stride_cols)
{
    #pragma omp parallel for
    for (int b = 0; b < batch_size; b++)
    for (int nk = 0; nk < num_kernels; nk++)
    for (int k = 0; k < out_depth; k++)
    for (int i = 0; i < out_rows; i++)
    for (int j = 0; j < out_cols; j++) {
        float s = 0;
        for (int z = 0; z < kernel_depth; z++) {
            int pz = k * stride_depth + z - pad_depth;
            if (pz >= 0 && pz < image_depth)
            for (int x = 0; x < kernel_rows; x++) {
                int px = i * stride_rows + x - pad_row;
                if (px >= 0 && px < image_rows)
                for (int y = 0; y < kernel_cols; y++) {
                    int py = j * stride_cols + y - pad_col;
                    if (py >= 0 && py < image_cols) {
                        for (int c = 0; c < channels; c++)
                            s += kernel[(((nk * channels + c) * kernel_depth + z) * kernel_rows + x) * kernel_cols + y]
                               * image[(((b * channels + c) * image_depth + pz) * image_rows + px) * image_cols + py];
                    }
                }
            }
        }
        output[(((b * num_kernels + nk) * out_depth + k) * out_rows + i) * out_cols + j] = s;
    }
}

void cpu_conv2D(ConvolDescriptor *D)
{

#ifdef CPU_DEBUG
        printf("conv2D:\n");
        printf("KHxKW: %dx%d, PAD: %dx%d, SHxSW: %dx%d\n", D->kr, D->kc, D->padrt, D->padcl, D->sr, D->sc);
        printf(" input   : "); _profile_cpu_tensor(D->I);
        printf(" filters : "); _profile_cpu_tensor(D->K);
	if (D->use_bias) {printf(" bias    : "); _profile_cpu_tensor(D->bias);}
#endif

if (D->K->shape[2] == 3 && D->K->shape[3] == 3 && D->padrt == 1 && D->padcr == 1 && D->sr == 1){
  int img_dim = D->ir; // or D->ic since the image is always a square
  int in_ch = D->iz;
  int out_ch = D->O->shape[1];

  // Padding and stride expected to always be symmetric
  int pad_vertical = D->padrt;
  int pad_horizontal = D->padcr;
  int stride = D->sr;

  if (img_dim <= 0 || in_ch <= 0 || out_ch <= 0) {
      fprintf(stderr, "ERROR: img_dim, in_ch, out_ch must be positive.\n");
  }
  if (pad_horizontal < 0 || pad_horizontal > 1) {
      fprintf(stderr, "ERROR: pad_horizontal must be 0 or 1.\n");
  }
  if (pad_vertical < 0 || pad_vertical > 1) {
      fprintf(stderr, "ERROR: pad_vertical must be 0 or 1.\n");
  }
  if (stride != 1 && stride != 2) {
      fprintf(stderr, "ERROR: stride must be 1 or 2.\n");
  }
  if (stride == 2 && (img_dim % 2) != 0) {
      fprintf(stderr, "ERROR: img_dim must be even when stride is 2.\n");
  }

  const int beats_per_row  = (img_dim + FLOATS_PER_BEAT - 1) / FLOATS_PER_BEAT;
  const int out_dim        = (stride == 1) ? img_dim : (img_dim / 2);
  const int beats_per_orow = (out_dim + FLOATS_PER_BEAT - 1) / FLOATS_PER_BEAT;

  const int img_beats      = in_ch  * img_dim * beats_per_row;
  const int total_w_floats = out_ch * in_ch * 9;
  const int w_beats        = (total_w_floats + FLOATS_PER_BEAT - 1) / FLOATS_PER_BEAT;
  const int bias_beats     = (out_ch + FLOATS_PER_BEAT - 1) / FLOATS_PER_BEAT;
  const int wb_beats       = w_beats + bias_beats;
  const int out_beats      = out_ch * out_dim * beats_per_orow;

  const size_t img_sz = (size_t)img_beats * BEAT_BYTES;
  const size_t wb_sz  = (size_t)wb_beats  * BEAT_BYTES;
  const size_t out_sz = (size_t)out_beats * BEAT_BYTES;

  /* -------------------------------------------------------------- */
  /* [0] Retrieve input, weight and bias   */
  /* -------------------------------------------------------------- */
  size_t img_elems = (size_t)in_ch * img_dim * img_dim;
  float *img_ref = D->I->ptr;
  if (!img_ref) {
    printf("!!! Error creating img_ref \n");
    //return;
  }

  size_t wb_elems = (size_t)total_w_floats + (size_t)out_ch;
  float *wb_flat  = D->K->ptr;
  if (!wb_flat) {
    printf("!!! Error creating wb_flat \n");
    //free(img_ref); 
    //return; 
  }

  const float *weights_ref = wb_flat;                  /* first total_w_floats values */
  const float *bias_ref    = D->bias->ptr; /* last out_ch values */

  struct timeval t0, t1;
  gettimeofday(&t0, NULL);

  /* -------------------------------------------------------------- */
  /* [1] Allocate HyperRAM buffers                                  */
  /* -------------------------------------------------------------- */
  printf("[1] Allocating HyperRAM buffers..."); fflush(stdout);

  uint8_t *img_buf = (uint8_t *)ubuf_create(img_sz, 0);
  assert(img_buf); uint64_t img_phys = ubuf_get_phys(img_buf); assert(img_phys);

  uint8_t *wb_buf  = (uint8_t *)ubuf_create(wb_sz, 0);
  assert(wb_buf);  uint64_t wb_phys  = ubuf_get_phys(wb_buf);  assert(wb_phys);

  uint8_t *out_buf = (uint8_t *)ubuf_create(out_sz, 0);
  assert(out_buf); uint64_t out_phys = ubuf_get_phys(out_buf); assert(out_phys);

  memset(img_buf, 0, img_sz);
  memset(wb_buf,  0, wb_sz);

  /* Sentinel fill so we can detect "IP never wrote here". */
  for (size_t i = 0; i < out_sz / BEAT_BYTES; i++)
      for (int k = 0; k < FLOATS_PER_BEAT; k++)
          pack_float(out_buf + i * BEAT_BYTES, k, -999.0f);

  printf(" done.\n");

  /* -------------------------------------------------------------- */
  /* [2] Pack image into beats (row-major, 16 floats/beat)          */
  /* -------------------------------------------------------------- */
  printf("\n[2] Packing image...");
  for (int ic = 0; ic < in_ch; ic++) {
      for (int r = 0; r < img_dim; r++) {
          int beat_idx = ic * img_dim * beats_per_row + r * beats_per_row;
          for (int b = 0; b < beats_per_row; b++) {
              uint8_t *beat = img_buf + (size_t)(beat_idx + b) * BEAT_BYTES;
              for (int k = 0; k < FLOATS_PER_BEAT; k++) {
                  int col = b * FLOATS_PER_BEAT + k;
                  float v = 0.0f;
                  if (col < img_dim)
                      v = img_ref[((size_t)ic * img_dim + r) * img_dim + col];
                  pack_float(beat, k, v);
              }
          }
      }
  }
  printf(" done.\n");

  /* -------------------------------------------------------------- */
  /* [3] Pack weights + bias                                        */
  /* -------------------------------------------------------------- */
  printf("[3] Packing weights + bias...");
  {
      for (int b = 0; b < w_beats; b++) {
          uint8_t *beat = wb_buf + (size_t)b * BEAT_BYTES;
          for (int k = 0; k < FLOATS_PER_BEAT; k++) {
              int fi = b * FLOATS_PER_BEAT + k;
              pack_float(beat, k, (fi < total_w_floats) ? weights_ref[fi] : 0.0f);
          }
      }

      for (int b = 0; b < bias_beats; b++) {
          uint8_t *beat = wb_buf + (size_t)(w_beats + b) * BEAT_BYTES;
          for (int k = 0; k < FLOATS_PER_BEAT; k++) {
              int oc = b * FLOATS_PER_BEAT + k;
              pack_float(beat, k, (oc < out_ch) ? bias_ref[oc] : 0.0f);
          }
      }
  }
  printf(" done.\n");

  int ret = ubuf_sync();
  assert(ret == 0);
  printf("    ubuf_sync OK\n");

  /* -------------------------------------------------------------- */
  /* [4] Init + program IP                                          */
  /* -------------------------------------------------------------- */
  printf("\n[4] Initialising IP...");
  XConv2d_accel accel;
  ret = XConv2d_accel_Initialize(&accel, "conv2d_accel");
  assert(ret == XST_SUCCESS);
  printf(" done.\n");

  printf("[5] Programming registers...\n");
  XConv2d_accel_Set_master_axi_lp  (&accel, img_phys);
  XConv2d_accel_Set_master_axi_wb  (&accel, wb_phys);
  XConv2d_accel_Set_output_mem     (&accel, out_phys);
  XConv2d_accel_Set_img_dim        (&accel, img_dim);
  XConv2d_accel_Set_in_ch          (&accel, in_ch);
  XConv2d_accel_Set_out_ch         (&accel, out_ch);
  XConv2d_accel_Set_pad_vertical   (&accel, pad_vertical);
  XConv2d_accel_Set_pad_horizontal (&accel, pad_horizontal);
  XConv2d_accel_Set_stride         (&accel, stride);

  /* Register readback sanity check. */
  assert(XConv2d_accel_Get_master_axi_lp(&accel) == img_phys);
  assert(XConv2d_accel_Get_master_axi_wb(&accel) == wb_phys);
  assert(XConv2d_accel_Get_output_mem(&accel)    == out_phys);
  printf("    register readback OK\n");

  gettimeofday(&t1, NULL);
  double dt = (t1.tv_sec - t0.tv_sec) * 1000.0
            + (t1.tv_usec - t0.tv_usec) / 1000.0;
  printf("Input/output operations done in %.3f ms\n", dt);

  /* -------------------------------------------------------------- */
  /* [5] Run                                                        */
  /* -------------------------------------------------------------- */
  printf("[6.1] HW Computing...");
  // struct timeval t0, t1;
  gettimeofday(&t0, NULL);

  XConv2d_accel_Start(&accel);
  while (XConv2d_accel_IsDone(&accel) == 0);

  ret = ubuf_sync();
  assert(ret == 0);

  gettimeofday(&t1, NULL);
  dt = (t1.tv_sec - t0.tv_sec) * 1000.0
            + (t1.tv_usec - t0.tv_usec) / 1000.0;
  printf(" done in %.3f ms\n", dt);

  printf("[6.2] CPU Computing...");

  gettimeofday(&t0, NULL);

  if (D->mem_level > 1) cpu_low_mem_conv3D(D->I->shape[0],
      D->iz, 1, D->ir, D->ic, D->I->ptr,
      D->nk, 1, D->kr, D->kc, D->K->ptr,
      1, D->r, D->c, D->O->ptr,
      0, D->padrt, D->padcl,
      1, D->sr, D->sc);
  else cpu_im2col_conv2D(D);

  int osize=D->z*D->r*D->c;
  //bias
  if (D->use_bias) {
    #pragma omp parallel for
    for(int b=0;b<D->O->shape[0];b++) {
      float *ptrO=D->O->ptr+(b*osize);
      for(int z=0;z<D->O->shape[1];z++)
      for(int r=0;r<D->O->shape[2];r++)
      for(int c=0;c<D->O->shape[3];c++,ptrO++)
      (*ptrO)+=D->bias->ptr[z];
    }
  }

  gettimeofday(&t1, NULL);
  dt = (t1.tv_sec - t0.tv_sec) * 1000.0
            + (t1.tv_usec - t0.tv_usec) / 1000.0;
  printf(" done in %.3f ms\n", dt);

  /* -------------------------------------------------------------- */
  /* [6] Verify against CPU reference                               */
  /* -------------------------------------------------------------- */
  printf("\n[7] Verifying output against CPU reference...\n");
  int   errors = 0, checked = 0;
  float max_abs_err = 0.0f;
  const float tol = 1e-3f;

  vector<float> accel_pred;

  for (int oc = 0; oc < out_ch; oc++) {
      for (int orr = 0; orr < out_dim; orr++) {
          for (int b = 0; b < beats_per_orow; b++) {
              int out_idx = oc * out_dim * beats_per_orow
                          + orr * beats_per_orow + b;
              const uint8_t *beat = out_buf + (size_t)out_idx * BEAT_BYTES;
              for (int k = 0; k < FLOATS_PER_BEAT; k++) {
                  int occ = b * FLOATS_PER_BEAT + k;
                  if (occ >= out_dim) continue;

                  float got = unpack_float(beat, k);
                  accel_pred.push_back(got);     
              }
          }
      }
  }

  for (int pixel = 0; pixel < accel_pred.size(); pixel++){

    float got = accel_pred[pixel];
    float exp = D->O->ptr[pixel];

    float err = fabsf(got - exp);
    if (err > max_abs_err) max_abs_err = err;
    checked++;

    if (err > tol) {
        if (errors < 20) {
            const char *note = "";
            if (fabsf(got + 999.0f) < 1e-3f)
                note = "  <-- SENTINEL (IP never wrote)";
            printf("    [FAIL] got=%.4f%s\n", got, note);
        }
        errors++;
    }

  }

  printf("    Checked %d values.  max_abs_err=%.6f\n", checked, max_abs_err);
  printf("\n========== SUMMARY ==========\n");
  printf("  Result : %s (%d error%s)\n",
          errors == 0 ? "PASS" : "FAIL", errors, errors == 1 ? "" : "s");
  printf("=============================\n");

  /* -------------------------------------------------------------- */
  /* Cleanup                                                        */
  /* -------------------------------------------------------------- */
  // free(img_ref);
  // free(wb_flat);
  XConv2d_accel_Release(&accel);
  ubuf_destroy(img_buf);
  ubuf_destroy(wb_buf);
  ubuf_destroy(out_buf);

} else {
  if (D->mem_level > 1) cpu_low_mem_conv3D(D->I->shape[0],
      D->iz, 1, D->ir, D->ic, D->I->ptr,
      D->nk, 1, D->kr, D->kc, D->K->ptr,
      1, D->r, D->c, D->O->ptr,
      0, D->padrt, D->padcl,
      1, D->sr, D->sc);
  else cpu_im2col_conv2D(D);

  int osize=D->z*D->r*D->c;
  //bias
  if (D->use_bias) {
    #pragma omp parallel for
    for(int b=0;b<D->O->shape[0];b++) {
      float *ptrO=D->O->ptr+(b*osize);
      for(int z=0;z<D->O->shape[1];z++)
      for(int r=0;r<D->O->shape[2];r++)
      for(int c=0;c<D->O->shape[3];c++,ptrO++)
      (*ptrO)+=D->bias->ptr[z];
    }
  }
}

#ifdef CPU_DEBUG
  printf(" output  : "); _profile_cpu_tensor(D->O);

  #ifdef WRITE_TENSORS_TO_FILE

  // output
  float *p = D->O->ptr;
  int size = D->O->size;
  float *buf2 = (float *)malloc(size*sizeof(float));
  int height = D->O->shape[2];
  int width = D->O->shape[3];
  int CPO = 4;
  for (int o=0; o < D->O->shape[1]; o++) {
    for (int h=0; h < D->O->shape[2]; h++) {
      for (int w=0; w < D->O->shape[3]; w++) {
    	  int go = o / CPO;
	      int oo = o % CPO;
        int addr_in = (o * height * width) + (h * width) + w;
	      int addr_out = (go * height * width * CPO) + (h * width * CPO) + (w * CPO) + oo;
        buf2[addr_out] = p[addr_in];
      }
    }
  }
  char filename[200];
  sprintf(filename, "conv2d_output_%03d.bin", id_write_output);
  FILE *fd = fopen(filename, "w");
  if (fd == NULL) {printf("Error, not able to open file for write\n"); exit(1);}
  fwrite(buf2, sizeof(float), size, fd);
  fclose(fd);
  free(buf2);

  // input
  float *pi = D->I->ptr;
  int I = D->I->shape[1];
  int H = D->I->shape[2];
  int W = D->I->shape[3];
  int CPI = 4;
  int I_final = I;
  if ((I % CPI) != 0) I_final = ((I + CPI - 1) / CPI) * CPI;
  int size_buf = I_final * H * W;
  float *buf = (float *)malloc(size_buf * sizeof(float));
  memset(buf, 0, size_buf * sizeof(float));
  for (int i=0; i < I; i++) {
    for (int h=0; h < H; h++) {
      for (int w=0; w < W; w++) {
        int addr_in = (i * H * W) + (h * W) + w;
        int gi = i / CPI;
        int oi = i % CPI;
        int addr_out = (gi * H * W * CPI) + (h * W * CPI) + (w * CPI) + oi;
        buf[addr_out] = pi[addr_in];
      }
    }
  }
  char filename_in[200];
  sprintf(filename_in, "conv2d_input_%03d.bin", id_write_output);
  FILE *fd_in = fopen(filename_in, "w");
  if (fd_in == NULL) {printf("Error, not able to open file for write\n"); exit(1);}
  fwrite(buf, sizeof(float), size_buf, fd);
  fclose(fd_in);
  free(buf);
  id_write_output++;
  #endif
#endif
}

void cpu_low_mem_conv3D_grad(int batch_size,
        int channels, int image_depth, int image_rows, int image_cols, const float *image,
        int num_kernels, int kernel_depth, int kernel_rows, int kernel_cols, float *kernel,
        int out_depth, int out_rows, int out_cols, const float *delta,
        int pad_depth, int pad_row, int pad_col,
        int stride_depth, int stride_rows, int stride_cols)
{
    int kernel_size = num_kernels * channels * kernel_depth * kernel_rows * kernel_cols;
    for (int b = 0; b < batch_size; b++) {
        #pragma omp parallel for
        /* for (int nk = 0; nk < num_kernels; nk++)
        for (int c = 0; c < channels; c++)
        for (int z = 0; z < kernel_depth; z++)
        for (int x = 0; x < kernel_rows; x++)
        for (int y = 0; y < kernel_cols; y++) { */
        for (int tid = 0; tid < kernel_size; tid++) {
            int nk = tid;
            int y = nk % kernel_cols; nk /= kernel_cols;
            int x = nk % kernel_rows; nk /= kernel_rows;
            int z = nk % kernel_depth; nk /= kernel_depth;
            int c = nk % channels; nk /= channels;

            float s = 0.0;
            for (int k = 0; k < out_depth; k++) {
                int pz = k * stride_depth + z - pad_depth;
                if (pz < 0) continue;
                if (pz >= image_depth) continue;
                for (int i = 0; i < out_rows; i++) {
                    int px = i * stride_rows - pad_row + x;
                    if (px < 0) continue;
                    if (px >= image_rows) continue;
                    for (int j = 0; j < out_cols; j++) {
                        int py = j * stride_cols - pad_col + y;
                        if (py < 0) continue;
                        if (py >= image_cols) continue;
                        s += image[(((b * channels + c) * image_depth + pz) * image_rows + px) * image_cols + py] *
                            delta[(((b * num_kernels + nk) * out_depth + k) * out_rows + i) * out_cols + j];
                    }
                }
            }
            // kernel[((((nk * channels + c) * kernel_depth + z) * kernel_rows + x) * kernel_cols) + y] = s;
            kernel[tid] += s;
        }
    }
}

void cpu_conv2D_grad(ConvolDescriptor *D)
{
    if (D->mem_level > 1) cpu_low_mem_conv3D_grad(D->I->shape[0],
        D->iz, 1, D->ir, D->ic, D->I->ptr,
        D->nk, 1, D->kr, D->kc, D->gK->ptr,
        1, D->r, D->c, D->D->ptr,
        0, D->padrt, D->padcl,
        1, D->sr, D->sc);
    else cpu_im2col_conv2D_grad(D);

  //bias
  int osize=D->z*D->r*D->c;
  //#pragma omp parallel for
  if (D->use_bias) {
    for(int b=0;b<D->D->shape[0];b++) {
      float *ptrD=D->D->ptr+(b*osize);
      for(int z=0;z<D->D->shape[1];z++)
      for(int r=0;r<D->D->shape[2];r++)
      for(int c=0;c<D->D->shape[3];c++,ptrD++)
      D->gbias->ptr[z]+=(*ptrD);
    }
  }
}

void cpu_low_mem_conv3D_back(int batch_size,
        int channels, int image_depth, int image_rows, int image_cols, float *image,
        int num_kernels, int kernel_depth, int kernel_rows, int kernel_cols, const float *kernel,
        int out_depth, int out_rows, int out_cols, const float *delta,
        int pad_depth, int pad_row, int pad_col,
        int stride_depth, int stride_rows, int stride_cols)
{
    #pragma omp parallel for
    for (int b = 0; b < batch_size; b++)
    for (int c = 0; c < channels; c++)
    for (int k = 0; k < out_depth; k++)
    for (int i = 0; i < out_rows; i++)
    for (int j = 0; j < out_cols; j++)
        for (int z = 0; z < kernel_depth; z++) {
            int pz = k * stride_depth + z - pad_depth;
            if (pz < 0) continue;
            if (pz >= image_depth) continue;
            for (int x = 0; x < kernel_rows; x++) {
                int px = i * stride_rows - pad_row + x;
                if (px < 0) continue;
                if (px >= image_rows) continue;
                for (int y = 0; y < kernel_cols; y++) {
                    int py = j * stride_cols - pad_col + y;
                    if (py < 0) continue;
                    if (py >= image_cols) continue;
                    float s = 0.0;
                    for (int nk = 0; nk < num_kernels; nk++)
                        s += delta[(((b * num_kernels + nk) * out_depth + k) * out_rows + i) * out_cols + j]
                           * kernel[(((nk * channels + c) * kernel_depth + z) * kernel_rows + x) * kernel_cols + y];
                    image[(((b * channels + c) * image_depth + pz) * image_rows + px) * image_cols + py] += s;
                }
            }
        }
}

void cpu_conv2D_back(ConvolDescriptor *D)
{
    if (D->mem_level > 1) cpu_low_mem_conv3D_back(D->I->shape[0],
        D->iz, 1, D->ir, D->ic, D->ID->ptr,
        D->nk, 1, D->kr, D->kc, D->K->ptr,
        1, D->r, D->c, D->D->ptr,
        0, D->padrt, D->padcl,
        1, D->sr, D->sc);
    else cpu_im2col_conv2D_back(D);
}


void cpu_conv3D(ConvolDescriptor3D *D){
    cpu_low_mem_conv3D(D->I->shape[0],
        D->iz, D->id, D->ir, D->ic, D->I->ptr,
        D->nk, D->kd, D->kr, D->kc, D->K->ptr,
        D->d, D->r, D->c, D->O->ptr,
        D->paddf, D->padrt, D->padcl,
        D->sd, D->sr, D->sc);
}

void cpu_conv3D_grad(ConvolDescriptor3D *D){
    cpu_low_mem_conv3D_grad(D->I->shape[0],
        D->iz, D->id, D->ir, D->ic, D->I->ptr,
        D->nk, D->kd, D->kr, D->kc, D->gK->ptr,
        D->d, D->r, D->c, D->D->ptr,
        D->paddf, D->padrt, D->padcl,
        D->sd, D->sr, D->sc);
}

void cpu_conv3D_back(ConvolDescriptor3D *D){
    cpu_low_mem_conv3D_back(D->I->shape[0],
        D->iz, D->id, D->ir, D->ic, D->ID->ptr,
        D->nk, D->kd, D->kr, D->kc, D->K->ptr,
        D->d, D->r, D->c, D->D->ptr,
        D->paddf, D->padrt, D->padcl,
        D->sd, D->sr, D->sc);
}
