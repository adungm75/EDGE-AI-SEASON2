#include "infer.h"
#include <math.h>
#include <string.h>
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"
#include "model_config.h"

static const char *TAG = "infer";

static tflite::MicroInterpreter *s_det, *s_txt;
static int8_t s_lut[256];             /* pixel 0..255 -> int8 da quantize */
#define N_LEVELS 2                    /* strides 16 (15x20) va 8 (30x40) */
#define MAX_CAND 256
struct level_t { int H, W; size_t box, cls; };
static level_t s_lv[N_LEVELS];
static int n_lv;

static tflite::MicroInterpreter *load(const unsigned char *data, int arena_kb, const char *name)
{
    static tflite::MicroMutableOpResolver<RESOLVER_SIZE> ops;
    static bool ops_ready;
    if (!ops_ready) { REGISTER_OPS(ops); ops_ready = true; }
    const tflite::Model *model = tflite::GetModel(data);
    if (model->version() != TFLITE_SCHEMA_VERSION) { ESP_LOGE(TAG, "%s: sai schema version", name); return nullptr; }
    uint8_t *arena = (uint8_t *)heap_caps_aligned_alloc(16, arena_kb * 1024, MALLOC_CAP_SPIRAM);
    if (!arena) { ESP_LOGE(TAG, "%s: khong cap phat duoc %d KB PSRAM", name, arena_kb); return nullptr; }
    auto *it = new tflite::MicroInterpreter(model, ops, arena, arena_kb * 1024);
    if (it->AllocateTensors() != kTfLiteOk) { ESP_LOGE(TAG, "%s: AllocateTensors loi (xem log op thieu)", name); return nullptr; }
    ESP_LOGI(TAG, "%s OK | arena dung %u / %d KB", name, (unsigned)it->arena_used_bytes() / 1024, arena_kb);
    return it;
}

int infer_init(void)
{
    s_det = load(DET_MODEL_DATA, DET_ARENA_KB, "detection");
    s_txt = load(TXT_MODEL_DATA, TXT_ARENA_KB, "textcnn");
    if (!s_det || !s_txt) { s_det = s_txt = nullptr; return -1; }

    TfLiteTensor *in = s_det->input(0);
    bool ok = in->type == kTfLiteInt8 && in->bytes == IMG_BYTES && s_det->outputs_size() == 2 * N_LEVELS;
    for (size_t i = 0; ok && i < s_det->outputs_size(); i++) {
        TfLiteTensor *o = s_det->output(i);
        if (o->dims->size != 4) { ok = false; break; }
        int c = o->dims->data[3], lv = -1;
        for (int k = 0; k < n_lv; k++) if (s_lv[k].H == o->dims->data[1]) lv = k;
        if (lv < 0) { lv = n_lv++; if (lv >= N_LEVELS) { ok = false; break; } s_lv[lv].H = o->dims->data[1]; s_lv[lv].W = o->dims->data[2]; }
        if (c == 4) s_lv[lv].box = i; else if (c == NUM_CLASSES) s_lv[lv].cls = i; else ok = false;
    }
    if (!ok) {
        ESP_LOGE(TAG, "detection: can input int8 1x240x320x3, %d output (box x4 + cls x%d) cho %d muc", 2 * N_LEVELS, NUM_CLASSES, N_LEVELS);
        s_det = s_txt = nullptr;
        return -1;
    }
    for (int v = 0; v < 256; v++)
        s_lut[v] = (int8_t)fminf(127, fmaxf(-128, roundf(v / 255.f / in->params.scale + in->params.zero_point)));

    if (s_txt->output(0)->dims->data[s_txt->output(0)->dims->size - 1] != NUM_INTENTS) {
        ESP_LOGE(TAG, "textcnn: output can %d intent", NUM_INTENTS);
        s_det = s_txt = nullptr;
        return -1;
    }
    ESP_LOGI(TAG, "vocab %d tu", VOCAB_LEN);
    return 0;
}

static float deq(const TfLiteTensor *t, int i)
{
    return t->type == kTfLiteInt8 ? (t->data.int8[i] - t->params.zero_point) * t->params.scale : t->data.f[i];
}

int infer_detect(const uint8_t *rgb, det_t *out, int max)
{
    if (!s_det) return -1;
    TfLiteTensor *in = s_det->input(0);
    for (int i = 0; i < IMG_BYTES; i++) in->data.int8[i] = s_lut[rgb[i]];
    if (s_det->Invoke() != kTfLiteOk) return -1;
    static det_t cand[MAX_CAND];
    int n = 0;
    for (int k = 0; k < n_lv; k++) {
        const level_t &l = s_lv[k];
        TfLiteTensor *tb = s_det->output(l.box), *tc = s_det->output(l.cls);
        int cells = l.H * l.W;
        float *g = (float *)malloc(cells * (4 + NUM_CLASSES) * sizeof(float));
        if (!g) return -1;
        for (int i = 0; i < cells * 4; i++) g[i] = deq(tb, i);
        float *c = g + cells * 4;
        for (int i = 0; i < cells * NUM_CLASSES; i++) c[i] = deq(tc, i);
        n = decode_level(g, c, l.H, l.W, CONF_THRESH, cand, n, MAX_CAND);
        free(g);
    }
    n = nms_dets(cand, n, NMS_IOU);
    if (n > max) n = max;
    memcpy(out, cand, n * sizeof(det_t));
    return n;
}

int infer_intent(const char *norm_q)
{
    if (!s_txt) return -1;
    int32_t ids[SEQ_LEN];
    tokenize(norm_q, VOCAB_DATA, VOCAB_LEN, ids);
    TfLiteTensor *in = s_txt->input(0);
    for (int i = 0; i < SEQ_LEN; i++) {
        if (in->type == kTfLiteInt64) in->data.i64[i] = ids[i];
        else if (in->type == kTfLiteInt32) in->data.i32[i] = ids[i];
        else if (in->type == kTfLiteFloat32) in->data.f[i] = ids[i];
        else { ESP_LOGE(TAG, "textcnn: kieu input %d chua ho tro", in->type); return -1; }
    }
    if (s_txt->Invoke() != kTfLiteOk) return -1;
    TfLiteTensor *o = s_txt->output(0);
    int best = 0;
    for (int k = 1; k < NUM_INTENTS; k++) if (deq(o, k) > deq(o, best)) best = k;
    return best;
}
