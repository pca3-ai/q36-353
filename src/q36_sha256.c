#include "q36_sha256.h"

#include <errno.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

typedef struct q36_sha256 {
    uint32_t h[8];
    uint64_t bytes;
    uint8_t block[64];
    size_t used;
} q36_sha256;

static uint32_t rotate_right(uint32_t value, uint32_t count) {
    return (value >> count) | (value << (32U - count));
}

static void transform(q36_sha256 * state, const uint8_t block[64]) {
    static const uint32_t constants[64] = {
        0x428a2f98U,0x71374491U,0xb5c0fbcfU,0xe9b5dba5U,0x3956c25bU,0x59f111f1U,0x923f82a4U,0xab1c5ed5U,
        0xd807aa98U,0x12835b01U,0x243185beU,0x550c7dc3U,0x72be5d74U,0x80deb1feU,0x9bdc06a7U,0xc19bf174U,
        0xe49b69c1U,0xefbe4786U,0x0fc19dc6U,0x240ca1ccU,0x2de92c6fU,0x4a7484aaU,0x5cb0a9dcU,0x76f988daU,
        0x983e5152U,0xa831c66dU,0xb00327c8U,0xbf597fc7U,0xc6e00bf3U,0xd5a79147U,0x06ca6351U,0x14292967U,
        0x27b70a85U,0x2e1b2138U,0x4d2c6dfcU,0x53380d13U,0x650a7354U,0x766a0abbU,0x81c2c92eU,0x92722c85U,
        0xa2bfe8a1U,0xa81a664bU,0xc24b8b70U,0xc76c51a3U,0xd192e819U,0xd6990624U,0xf40e3585U,0x106aa070U,
        0x19a4c116U,0x1e376c08U,0x2748774cU,0x34b0bcb5U,0x391c0cb3U,0x4ed8aa4aU,0x5b9cca4fU,0x682e6ff3U,
        0x748f82eeU,0x78a5636fU,0x84c87814U,0x8cc70208U,0x90befffaU,0xa4506cebU,0xbef9a3f7U,0xc67178f2U
    };
    uint32_t w[64];
    for (uint32_t i=0U;i<16U;++i) w[i]=((uint32_t)block[4U*i]<<24)|((uint32_t)block[4U*i+1U]<<16)|
        ((uint32_t)block[4U*i+2U]<<8)|(uint32_t)block[4U*i+3U];
    for (uint32_t i=16U;i<64U;++i) {
        const uint32_t x=w[i-15U],y=w[i-2U];
        const uint32_t s0=rotate_right(x,7U)^rotate_right(x,18U)^(x>>3U);
        const uint32_t s1=rotate_right(y,17U)^rotate_right(y,19U)^(y>>10U);
        w[i]=w[i-16U]+s0+w[i-7U]+s1;
    }
    uint32_t a=state->h[0],b=state->h[1],c=state->h[2],d=state->h[3];
    uint32_t e=state->h[4],f=state->h[5],g=state->h[6],h=state->h[7];
    for (uint32_t i=0U;i<64U;++i) {
        const uint32_t s1=rotate_right(e,6U)^rotate_right(e,11U)^rotate_right(e,25U);
        const uint32_t choice=(e&f)^((~e)&g);
        const uint32_t t1=h+s1+choice+constants[i]+w[i];
        const uint32_t s0=rotate_right(a,2U)^rotate_right(a,13U)^rotate_right(a,22U);
        const uint32_t majority=(a&b)^(a&c)^(b&c),t2=s0+majority;
        h=g;g=f;f=e;e=d+t1;d=c;c=b;b=a;a=t1+t2;
    }
    state->h[0]+=a;state->h[1]+=b;state->h[2]+=c;state->h[3]+=d;
    state->h[4]+=e;state->h[5]+=f;state->h[6]+=g;state->h[7]+=h;
}

static void update(q36_sha256 * state, const uint8_t * data, size_t bytes) {
    state->bytes+=(uint64_t)bytes;
    while(bytes>0U){
        size_t take=64U-state->used;if(take>bytes)take=bytes;
        memcpy(state->block+state->used,data,take);state->used+=take;data+=take;bytes-=take;
        if(state->used==64U){transform(state,state->block);state->used=0U;}
    }
}

q36_status q36_sha256_fd(int descriptor, uint8_t digest[32]) {
    q36_sha256 state={{0x6a09e667U,0xbb67ae85U,0x3c6ef372U,0xa54ff53aU,
                       0x510e527fU,0x9b05688cU,0x1f83d9abU,0x5be0cd19U},0U,{0},0U};
    uint8_t input[1024U*1024U];off_t offset=0;
    for(;;){ssize_t got=pread(descriptor,input,sizeof(input),offset);if(got<0){if(errno==EINTR)continue;
            return Q36_ERR_IO;}
        if(got==0)break;update(&state,input,(size_t)got);offset+=(off_t)got;}
    const uint64_t bits=state.bytes*8U;uint8_t tail[128]={0};tail[0]=0x80U;
    const size_t padding=state.used<56U?56U-state.used:120U-state.used;
    for(uint32_t i=0U;i<8U;++i)tail[padding+i]=(uint8_t)(bits>>(56U-8U*i));
    update(&state,tail,padding+8U);
    for(uint32_t i=0U;i<8U;++i)for(uint32_t j=0U;j<4U;++j)digest[4U*i+j]=(uint8_t)(state.h[i]>>(24U-8U*j));
    return Q36_OK;
}
