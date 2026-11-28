#include "logic.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

const char *const CLASS_NAMES[NUM_CLASSES] = {"bottle", "cup", "phone", "book", "mouse", "box", "toy_car"};
const char *const INTENT_NAMES[NUM_INTENTS] = {"COUNT", "EXIST", "LIST", "LOCATION", "OUT_OF_SCOPE"};

#define KW_MAX 6
static const char *const VN[NUM_CLASSES] = {"chai", "cốc", "điện thoại", "sách", "chuột", "hộp", "xe đồ chơi"};
/* tu khoa (khong dau) de biet cau hoi nhac toi class nao */
static const char *const KW[NUM_CLASSES][KW_MAX] = {
    {"chai", "binh"}, {"coc", "tach", "ly"}, {"thoai", "smartphone"}, {"sach"},
    {"chuot"}, {"hop", "thung"}, {"xe", "oto", "o to"},
};

/* Vietnamese accented letters (UTF-8 code points) -> base ASCII letter */
static const struct { uint16_t cp; char base; } FOLD[] = {{0xC0,'a'},{0xC1,'a'},{0xC2,'a'},{0xC3,'a'},{0xC4,'a'},{0xC5,'a'},{0xC7,'c'},{0xC8,'e'},{0xC9,'e'},{0xCA,'e'},{0xCB,'e'},{0xCC,'i'},{0xCD,'i'},{0xCE,'i'},{0xCF,'i'},{0xD1,'n'},{0xD2,'o'},{0xD3,'o'},{0xD4,'o'},{0xD5,'o'},{0xD6,'o'},{0xD9,'u'},{0xDA,'u'},{0xDB,'u'},{0xDC,'u'},{0xDD,'y'},{0xE0,'a'},{0xE1,'a'},{0xE2,'a'},{0xE3,'a'},{0xE4,'a'},{0xE5,'a'},{0xE7,'c'},{0xE8,'e'},{0xE9,'e'},{0xEA,'e'},{0xEB,'e'},{0xEC,'i'},{0xED,'i'},{0xEE,'i'},{0xEF,'i'},{0xF1,'n'},{0xF2,'o'},{0xF3,'o'},{0xF4,'o'},{0xF5,'o'},{0xF6,'o'},{0xF9,'u'},{0xFA,'u'},{0xFB,'u'},{0xFC,'u'},{0xFD,'y'},{0xFF,'y'},{0x100,'a'},{0x101,'a'},{0x102,'a'},{0x103,'a'},{0x104,'a'},{0x105,'a'},{0x106,'c'},{0x107,'c'},{0x108,'c'},{0x109,'c'},{0x10A,'c'},{0x10B,'c'},{0x10C,'c'},{0x10D,'c'},{0x10E,'d'},{0x10F,'d'},{0x110,'d'},{0x111,'d'},{0x112,'e'},{0x113,'e'},{0x114,'e'},{0x115,'e'},{0x116,'e'},{0x117,'e'},{0x118,'e'},{0x119,'e'},{0x11A,'e'},{0x11B,'e'},{0x11C,'g'},{0x11D,'g'},{0x11E,'g'},{0x11F,'g'},{0x120,'g'},{0x121,'g'},{0x122,'g'},{0x123,'g'},{0x124,'h'},{0x125,'h'},{0x128,'i'},{0x129,'i'},{0x12A,'i'},{0x12B,'i'},{0x12C,'i'},{0x12D,'i'},{0x12E,'i'},{0x12F,'i'},{0x130,'i'},{0x134,'j'},{0x135,'j'},{0x136,'k'},{0x137,'k'},{0x139,'l'},{0x13A,'l'},{0x13B,'l'},{0x13C,'l'},{0x13D,'l'},{0x13E,'l'},{0x143,'n'},{0x144,'n'},{0x145,'n'},{0x146,'n'},{0x147,'n'},{0x148,'n'},{0x14C,'o'},{0x14D,'o'},{0x14E,'o'},{0x14F,'o'},{0x150,'o'},{0x151,'o'},{0x154,'r'},{0x155,'r'},{0x156,'r'},{0x157,'r'},{0x158,'r'},{0x159,'r'},{0x15A,'s'},{0x15B,'s'},{0x15C,'s'},{0x15D,'s'},{0x15E,'s'},{0x15F,'s'},{0x160,'s'},{0x161,'s'},{0x162,'t'},{0x163,'t'},{0x164,'t'},{0x165,'t'},{0x168,'u'},{0x169,'u'},{0x16A,'u'},{0x16B,'u'},{0x16C,'u'},{0x16D,'u'},{0x16E,'u'},{0x16F,'u'},{0x170,'u'},{0x171,'u'},{0x172,'u'},{0x173,'u'},{0x174,'w'},{0x175,'w'},{0x176,'y'},{0x177,'y'},{0x178,'y'},{0x179,'z'},{0x17A,'z'},{0x17B,'z'},{0x17C,'z'},{0x17D,'z'},{0x17E,'z'},{0x1A0,'o'},{0x1A1,'o'},{0x1AF,'u'},{0x1B0,'u'},{0x1CD,'a'},{0x1CE,'a'},{0x1CF,'i'},{0x1D0,'i'},{0x1D1,'o'},{0x1D2,'o'},{0x1D3,'u'},{0x1D4,'u'},{0x1D5,'u'},{0x1D6,'u'},{0x1D7,'u'},{0x1D8,'u'},{0x1D9,'u'},{0x1DA,'u'},{0x1DB,'u'},{0x1DC,'u'},{0x1DE,'a'},{0x1DF,'a'},{0x1E0,'a'},{0x1E1,'a'},{0x1E6,'g'},{0x1E7,'g'},{0x1E8,'k'},{0x1E9,'k'},{0x1EA,'o'},{0x1EB,'o'},{0x1EC,'o'},{0x1ED,'o'},{0x1F0,'j'},{0x1F4,'g'},{0x1F5,'g'},{0x1F8,'n'},{0x1F9,'n'},{0x1FA,'a'},{0x1FB,'a'},{0x200,'a'},{0x201,'a'},{0x202,'a'},{0x203,'a'},{0x204,'e'},{0x205,'e'},{0x206,'e'},{0x207,'e'},{0x208,'i'},{0x209,'i'},{0x20A,'i'},{0x20B,'i'},{0x20C,'o'},{0x20D,'o'},{0x20E,'o'},{0x20F,'o'},{0x210,'r'},{0x211,'r'},{0x212,'r'},{0x213,'r'},{0x214,'u'},{0x215,'u'},{0x216,'u'},{0x217,'u'},{0x218,'s'},{0x219,'s'},{0x21A,'t'},{0x21B,'t'},{0x21E,'h'},{0x21F,'h'},{0x226,'a'},{0x227,'a'},{0x228,'e'},{0x229,'e'},{0x22A,'o'},{0x22B,'o'},{0x22C,'o'},{0x22D,'o'},{0x22E,'o'},{0x22F,'o'},{0x230,'o'},{0x231,'o'},{0x232,'y'},{0x233,'y'},{0x1E00,'a'},{0x1E01,'a'},{0x1E02,'b'},{0x1E03,'b'},{0x1E04,'b'},{0x1E05,'b'},{0x1E06,'b'},{0x1E07,'b'},{0x1E08,'c'},{0x1E09,'c'},{0x1E0A,'d'},{0x1E0B,'d'},{0x1E0C,'d'},{0x1E0D,'d'},{0x1E0E,'d'},{0x1E0F,'d'},{0x1E10,'d'},{0x1E11,'d'},{0x1E12,'d'},{0x1E13,'d'},{0x1E14,'e'},{0x1E15,'e'},{0x1E16,'e'},{0x1E17,'e'},{0x1E18,'e'},{0x1E19,'e'},{0x1E1A,'e'},{0x1E1B,'e'},{0x1E1C,'e'},{0x1E1D,'e'},{0x1E1E,'f'},{0x1E1F,'f'},{0x1E20,'g'},{0x1E21,'g'},{0x1E22,'h'},{0x1E23,'h'},{0x1E24,'h'},{0x1E25,'h'},{0x1E26,'h'},{0x1E27,'h'},{0x1E28,'h'},{0x1E29,'h'},{0x1E2A,'h'},{0x1E2B,'h'},{0x1E2C,'i'},{0x1E2D,'i'},{0x1E2E,'i'},{0x1E2F,'i'},{0x1E30,'k'},{0x1E31,'k'},{0x1E32,'k'},{0x1E33,'k'},{0x1E34,'k'},{0x1E35,'k'},{0x1E36,'l'},{0x1E37,'l'},{0x1E38,'l'},{0x1E39,'l'},{0x1E3A,'l'},{0x1E3B,'l'},{0x1E3C,'l'},{0x1E3D,'l'},{0x1E3E,'m'},{0x1E3F,'m'},{0x1E40,'m'},{0x1E41,'m'},{0x1E42,'m'},{0x1E43,'m'},{0x1E44,'n'},{0x1E45,'n'},{0x1E46,'n'},{0x1E47,'n'},{0x1E48,'n'},{0x1E49,'n'},{0x1E4A,'n'},{0x1E4B,'n'},{0x1E4C,'o'},{0x1E4D,'o'},{0x1E4E,'o'},{0x1E4F,'o'},{0x1E50,'o'},{0x1E51,'o'},{0x1E52,'o'},{0x1E53,'o'},{0x1E54,'p'},{0x1E55,'p'},{0x1E56,'p'},{0x1E57,'p'},{0x1E58,'r'},{0x1E59,'r'},{0x1E5A,'r'},{0x1E5B,'r'},{0x1E5C,'r'},{0x1E5D,'r'},{0x1E5E,'r'},{0x1E5F,'r'},{0x1E60,'s'},{0x1E61,'s'},{0x1E62,'s'},{0x1E63,'s'},{0x1E64,'s'},{0x1E65,'s'},{0x1E66,'s'},{0x1E67,'s'},{0x1E68,'s'},{0x1E69,'s'},{0x1E6A,'t'},{0x1E6B,'t'},{0x1E6C,'t'},{0x1E6D,'t'},{0x1E6E,'t'},{0x1E6F,'t'},{0x1E70,'t'},{0x1E71,'t'},{0x1E72,'u'},{0x1E73,'u'},{0x1E74,'u'},{0x1E75,'u'},{0x1E76,'u'},{0x1E77,'u'},{0x1E78,'u'},{0x1E79,'u'},{0x1E7A,'u'},{0x1E7B,'u'},{0x1E7C,'v'},{0x1E7D,'v'},{0x1E7E,'v'},{0x1E7F,'v'},{0x1E80,'w'},{0x1E81,'w'},{0x1E82,'w'},{0x1E83,'w'},{0x1E84,'w'},{0x1E85,'w'},{0x1E86,'w'},{0x1E87,'w'},{0x1E88,'w'},{0x1E89,'w'},{0x1E8A,'x'},{0x1E8B,'x'},{0x1E8C,'x'},{0x1E8D,'x'},{0x1E8E,'y'},{0x1E8F,'y'},{0x1E90,'z'},{0x1E91,'z'},{0x1E92,'z'},{0x1E93,'z'},{0x1E94,'z'},{0x1E95,'z'},{0x1E96,'h'},{0x1E97,'t'},{0x1E98,'w'},{0x1E99,'y'},{0x1EA0,'a'},{0x1EA1,'a'},{0x1EA2,'a'},{0x1EA3,'a'},{0x1EA4,'a'},{0x1EA5,'a'},{0x1EA6,'a'},{0x1EA7,'a'},{0x1EA8,'a'},{0x1EA9,'a'},{0x1EAA,'a'},{0x1EAB,'a'},{0x1EAC,'a'},{0x1EAD,'a'},{0x1EAE,'a'},{0x1EAF,'a'},{0x1EB0,'a'},{0x1EB1,'a'},{0x1EB2,'a'},{0x1EB3,'a'},{0x1EB4,'a'},{0x1EB5,'a'},{0x1EB6,'a'},{0x1EB7,'a'},{0x1EB8,'e'},{0x1EB9,'e'},{0x1EBA,'e'},{0x1EBB,'e'},{0x1EBC,'e'},{0x1EBD,'e'},{0x1EBE,'e'},{0x1EBF,'e'},{0x1EC0,'e'},{0x1EC1,'e'},{0x1EC2,'e'},{0x1EC3,'e'},{0x1EC4,'e'},{0x1EC5,'e'},{0x1EC6,'e'},{0x1EC7,'e'},{0x1EC8,'i'},{0x1EC9,'i'},{0x1ECA,'i'},{0x1ECB,'i'},{0x1ECC,'o'},{0x1ECD,'o'},{0x1ECE,'o'},{0x1ECF,'o'},{0x1ED0,'o'},{0x1ED1,'o'},{0x1ED2,'o'},{0x1ED3,'o'},{0x1ED4,'o'},{0x1ED5,'o'},{0x1ED6,'o'},{0x1ED7,'o'},{0x1ED8,'o'},{0x1ED9,'o'},{0x1EDA,'o'},{0x1EDB,'o'},{0x1EDC,'o'},{0x1EDD,'o'},{0x1EDE,'o'},{0x1EDF,'o'},{0x1EE0,'o'},{0x1EE1,'o'},{0x1EE2,'o'},{0x1EE3,'o'},{0x1EE4,'u'},{0x1EE5,'u'},{0x1EE6,'u'},{0x1EE7,'u'},{0x1EE8,'u'},{0x1EE9,'u'},{0x1EEA,'u'},{0x1EEB,'u'},{0x1EEC,'u'},{0x1EED,'u'},{0x1EEE,'u'},{0x1EEF,'u'},{0x1EF0,'u'},{0x1EF1,'u'},{0x1EF2,'y'},{0x1EF3,'y'},{0x1EF4,'y'},{0x1EF5,'y'},{0x1EF6,'y'},{0x1EF7,'y'},{0x1EF8,'y'},{0x1EF9,'y'}};

static float sig(float x) { return 1.f / (1.f + expf(-x)); }
static float clamp01(float x) { return x < 0 ? 0 : x > 1 ? 1 : x; }

static int by_score(const void *a, const void *b)
{
    float d = ((const det_t *)b)->score - ((const det_t *)a)->score;
    return (d > 0) - (d < 0);
}

static float box_iou(const det_t *a, const det_t *b)
{
    float w = fminf(a->x2, b->x2) - fmaxf(a->x1, b->x1);
    float h = fminf(a->y2, b->y2) - fmaxf(a->y1, b->y1);
    if (w <= 0 || h <= 0) return 0;
    float inter = w * h;
    float u = (a->x2 - a->x1) * (a->y2 - a->y1) + (b->x2 - b->x1) * (b->y2 - b->y1) - inter;
    return u > 0 ? inter / u : 0;
}

int nms_dets(det_t *out, int n, float iou)
{
    qsort(out, n, sizeof(det_t), by_score);
    int keep = 0;
    for (int i = 0; i < n; i++) {
        int ok = 1;
        for (int j = 0; j < keep && ok; j++)
            if (out[j].cls == out[i].cls && box_iou(&out[j], &out[i]) > iou) ok = 0;
        if (ok) out[keep++] = out[i];
    }
    return keep;
}

int decode_level(const float *box, const float *cls, int H, int W, float conf, det_t *out, int n, int max)
{
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            const float *b = box + (y * W + x) * 4, *c = cls + (y * W + x) * NUM_CLASSES;
            for (int k = 0; k < NUM_CLASSES; k++) {
                float s = sig(c[k]);
                if (s < conf || n >= max) continue;
                out[n++] = (det_t){k, s, clamp01((x + .5f - b[0]) / W), clamp01((y + .5f - b[1]) / H),
                                   clamp01((x + .5f + b[2]) / W), clamp01((y + .5f + b[3]) / H)};
            }
        }
    return n;
}

/* = decode_boxes + softmax + batched_nms trong baseline.ipynb */
int decode_grid(const float *g, int H, int W, float conf, float iou, det_t *out, int max)
{
    const int C = 5 + NUM_CLASSES;
    int n = 0;
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            const float *v = g + (y * W + x) * C;
            int best = 0;
            for (int k = 1; k < NUM_CLASSES; k++) if (v[5 + k] > v[5 + best]) best = k;
            float sum = 0;
            for (int k = 0; k < NUM_CLASSES; k++) sum += expf(v[5 + k] - v[5 + best]);
            float score = sig(v[0]) / sum;
            if (score < conf || n >= max) continue;
            float cx = (sig(v[1]) + x) / W, cy = (sig(v[2]) + y) / H, w = sig(v[3]), h = sig(v[4]);
            out[n++] = (det_t){best, score, clamp01(cx - w / 2), clamp01(cy - h / 2),
                               clamp01(cx + w / 2), clamp01(cy + h / 2)};
        }
    return nms_dets(out, n, iou);
}

static char fold_cp(unsigned cp)
{
    for (size_t i = 0; i < sizeof FOLD / sizeof FOLD[0]; i++)
        if (FOLD[i].cp == cp) return FOLD[i].base;
    return ' ';
}

void normalize_text(char *s)
{
    char *w = s;
    for (const unsigned char *r = (const unsigned char *)s; *r;) {
        unsigned c = *r;
        if (c >= 0xC0) {                       /* UTF-8 multi-byte: strip Vietnamese diacritics */
            int len = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : 2;
            unsigned cp = c & (0xFF >> (len + 1));
            int i = 1;
            for (; i < len && (r[i] & 0xC0) == 0x80; i++) cp = (cp << 6) | (r[i] & 0x3F);
            r += i;
            *w++ = fold_cp(cp);
            continue;
        }
        r++;
        if (c >= 'A' && c <= 'Z') *w++ = c - 'A' + 'a';
        else if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_') *w++ = c;
        else *w++ = ' ';
    }
    *w = 0;
}

void tokenize(const char *norm, const char *const *vocab, int nv, int32_t ids[SEQ_LEN])
{
    int n = 0;
    memset(ids, 0, SEQ_LEN * sizeof(int32_t));
    while (*norm && n < SEQ_LEN) {
        while (*norm == ' ') norm++;
        size_t len = strcspn(norm, " ");
        if (!len) break;
        int id = 1;
        for (int k = 0; k < nv; k++)
            if (strlen(vocab[k]) == len && !memcmp(vocab[k], norm, len)) { id = k + 2; break; }
        ids[n++] = id;
        norm += len;
    }
}

static int has_word(const char *norm, const char *w)
{
    size_t len = strlen(w);
    for (const char *p = norm; (p = strstr(p, w)); p++)
        if ((p == norm || p[-1] == ' ') && (p[len] == ' ' || p[len] == 0)) return 1;
    return 0;
}

static int find_class(const char *norm)
{
    for (int c = 0; c < NUM_CLASSES; c++)
        for (int k = 0; k < KW_MAX && KW[c][k]; k++)
            if (has_word(norm, KW[c][k])) return c;
    return -1;
}

void make_answer(int intent, const char *norm_q, const det_t *d, int n, char *out, size_t sz)
{
    const char *name = INTENT_NAMES[intent];
    if (!strcmp(name, "OUT_OF_SCOPE")) {
        snprintf(out, sz, "Câu hỏi nằm ngoài phạm vi.");
        return;
    }
    if (!strcmp(name, "LIST")) {
        int seen[NUM_CLASSES] = {0}, k = 0;
        for (int i = 0; i < n; i++) k += !seen[d[i].cls]++;
        size_t p = snprintf(out, sz, "Có %d loại đối tượng", k);
        const char *sep = ":";
        for (int c = 0; c < NUM_CLASSES && p < sz; c++)
            if (seen[c]) { p += snprintf(out + p, sz - p, "%s %s", sep, VN[c]); sep = ","; }
        if (p < sz) snprintf(out + p, sz - p, ".");
        return;
    }
    int c = find_class(norm_q);
    if (c < 0) {
        snprintf(out, sz, "Không xác định được đối tượng trong câu hỏi.");
        return;
    }
    int cnt = 0, best = -1;
    for (int i = 0; i < n; i++)
        if (d[i].cls == c) { cnt++; if (best < 0) best = i; }   /* d da sort theo score */
    if (!strcmp(name, "COUNT")) {
        snprintf(out, sz, "Có %d %s.", cnt, VN[c]);
    } else if (!strcmp(name, "EXIST")) {
        snprintf(out, sz, cnt ? "Có %s trong ảnh." : "Không có %s trong ảnh.", VN[c]);
    } else if (best < 0) {
        snprintf(out, sz, "Không thấy %s trong ảnh.", VN[c]);
    } else {
        float cx = (d[best].x1 + d[best].x2) / 2;
        snprintf(out, sz, "%s nằm %s.", VN[c], cx < 1.f / 3 ? "bên trái" : cx < 2.f / 3 ? "ở giữa" : "bên phải");
    }
}
