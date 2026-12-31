// ppg_dsp.h -- small, dependency-free PPG processing for the ESP32 display sketch.
#pragma once
#include <math.h>
#include <stdint.h>

namespace ppgcfg {
const uint32_t FINGER_IR_MIN = 30000;  
const int      LOST_AFTER    = 25;     
const int      WARMUP        = 150;    
const int      WIN           = 200;    
const int      MA            = 5;      
const float    DC_ALPHA      = 0.01f;  
const float    HP_ALPHA      = 0.06f;  
const float    AMP_DECAY     = 0.998f; 
const float    PEAK_FRAC     = 0.5f;   
const float    MIN_REL_AMP   = 0.002f; 
const uint32_t IBI_MIN_MS    = 333;    
const uint32_t IBI_MAX_MS    = 1500;   
const uint32_t BPM_STALE_MS  = 3000;   
const int      NIBI          = 8;      
const float    PI_MIN        = 0.1f;   
}

struct PpgResult {
  bool  finger;     
  bool  settling;   
  bool  bpmValid;
  float bpm;
  bool  rValid;
  float rRatio;     
  float pi;         
  bool  good;       
  float wave;       
  float waveAmp;    
};

class PpgProcessor {
 public:
  PpgProcessor() { reset(); }

  void reset() {
    started = false; lowRun = 0; since = 0; mi = 0; wi = 0; filled = 0;
    for (int k = 0; k < ppgcfg::MA; k++) { maR[k] = 0; maI[k] = 0; }
    for (int k = 0; k < ppgcfg::WIN; k++) { sqR[k] = 0; sqI[k] = 0; }
    s0 = s1 = s2 = 0; amp = 0; wave = 0;
    dcR = dcI = lpR = lpI = 0;
    haveBeat = false; lastBeat = 0; lastT = 0; nIbi = 0; ibiIdx = 0;
  }

  bool update(uint32_t red, uint32_t ir, uint32_t tMs) {
    using namespace ppgcfg;
    lastT = tMs;
    if (ir < FINGER_IR_MIN) {
      if (++lowRun >= LOST_AFTER) reset();
      return false;
    }
    lowRun = 0;
    float r = (float)red, i = (float)ir;
    if (!started) { started = true; dcR = lpR = r; dcI = lpI = i; since = 0; }

    dcR += DC_ALPHA * (r - dcR);  dcI += DC_ALPHA * (i - dcI);
    lpR += HP_ALPHA * (r - lpR);  lpI += HP_ALPHA * (i - lpI);

    maR[mi] = r - lpR;  maI[mi] = i - lpI;  mi = (mi + 1) % MA;
    float sR = 0, sI = 0;
    for (int k = 0; k < MA; k++) { sR += maR[k]; sI += maI[k]; }
    sR /= MA; sI /= MA;                       

    if (since < WARMUP) { since++; wave = 0; return false; }

    sqR[wi] = sR * sR;  sqI[wi] = sI * sI;
    wi = (wi + 1) % WIN;  if (filled < WIN) filled++;
    wave = sI;

    s2 = s1; s1 = s0; s0 = sI;
    amp = fmaxf(s0, amp * AMP_DECAY);

    if (s1 > s2 && s1 >= s0 && s1 > PEAK_FRAC * amp && amp > MIN_REL_AMP * dcI) {
      if (haveBeat) {
        uint32_t d = tMs - lastBeat;
        if (d < IBI_MIN_MS) return false;     
        if (d <= IBI_MAX_MS) {
          ibi[ibiIdx] = (float)d; ibiIdx = (ibiIdx + 1) % NIBI;
          if (nIbi < NIBI) nIbi++;
        } else { nIbi = 0; ibiIdx = 0; }      
      }
      lastBeat = tMs; haveBeat = true;
      return true;
    }
    return false;
  }

  float latestWave() const { return wave; }   

  PpgResult result() const {
    using namespace ppgcfg;
    PpgResult o;
    o.finger = started;
    o.settling = started && filled < WIN;
    o.bpmValid = false; o.bpm = 0; o.rValid = false; o.rRatio = 0;
    o.pi = 0; o.good = false; o.wave = wave; o.waveAmp = amp;
    if (!started) return o;

    if (filled > 0 && dcI > 0 && dcR > 0) {
      double a = 0, b = 0;
      for (int k = 0; k < WIN; k++) { a += sqR[k]; b += sqI[k]; }
      float rmsR = sqrtf((float)(a / filled)), rmsI = sqrtf((float)(b / filled));
      o.pi = 100.0f * rmsI / dcI;
      if (filled == WIN && rmsI > 0 && o.pi >= PI_MIN) {
        o.rRatio = (rmsR / dcR) / (rmsI / dcI);
        o.rValid = true;
      }
    }

    bool regular = false;
    if (nIbi >= 4 && haveBeat && (lastT - lastBeat) <= BPM_STALE_MS) {
      float t[NIBI];
      for (int k = 0; k < nIbi; k++) t[k] = ibi[k];
      for (int x = 1; x < nIbi; x++) {          
        float v = t[x]; int y = x - 1;
        while (y >= 0 && t[y] > v) { t[y + 1] = t[y]; y--; }
        t[y + 1] = v;
      }
      float med = (nIbi % 2) ? t[nIbi / 2] : 0.5f * (t[nIbi / 2 - 1] + t[nIbi / 2]);  // Fixed syntax error here
      o.bpm = 60000.0f / med;
      o.bpmValid = true;
      int ok = 0;
      for (int k = 0; k < nIbi; k++) if (fabsf(t[k] - med) <= 0.2f * med) ok++;
      regular = ok >= 0.75f * nIbi;
    }
    o.good = o.bpmValid && regular && o.pi >= PI_MIN;
    return o;
  }

 private:
  bool started; int lowRun, since;
  float dcR, dcI, lpR, lpI;
  float maR[ppgcfg::MA], maI[ppgcfg::MA]; int mi;
  float sqR[ppgcfg::WIN], sqI[ppgcfg::WIN]; int wi, filled;
  float s0, s1, s2, amp, wave;
  bool haveBeat; uint32_t lastBeat, lastT;
  float ibi[ppgcfg::NIBI]; int nIbi, ibiIdx;
};