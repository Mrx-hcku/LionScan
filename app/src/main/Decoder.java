package com.abhishek.lionscan;

import java.io.ByteArrayOutputStream;

/** Sampled dot brightness -> Reed-Solomon -> Ogg Opus file. Pure Java. */
public final class Decoder {
    private static final int PAR = 64;
    private static final int[] EXP = new int[512], LOG = new int[256];
    static {
        int x = 1;
        for (int i = 0; i < 255; i++) {
            EXP[i] = x; LOG[x] = i; x <<= 1;
            if ((x & 256) != 0) x ^= 0x11d;
        }
        for (int i = 255; i < 512; i++) EXP[i] = EXP[i - 255];
    }

    private static int mul(int a, int b) { return a == 0 || b == 0 ? 0 : EXP[LOG[a] + LOG[b]]; }
    private static int inv(int a) { return EXP[255 - LOG[a]]; }
    private static int eval(int[] p, int x) {
        int r = 0;
        for (int i = p.length - 1; i >= 0; i--) r = mul(r, x) ^ p[i];
        return r;
    }

    private static int[] syndromes(int[] msg) {
        int[] s = new int[PAR];
        for (int i = 0; i < PAR; i++) {
            int r = 0;
            for (int v : msg) r = mul(r, EXP[i]) ^ v;
            s[i] = r;
        }
        return s;
    }

    private static boolean allZero(int[] a) {
        for (int v : a) if (v != 0) return false;
        return true;
    }

    private static void correct(int[] msg) throws Exception {
        int[] s = syndromes(msg);
        if (allZero(s)) return;
        int[] loc = new int[PAR + 1], prev = new int[PAR + 1];
        loc[0] = prev[0] = 1;
        int len = 0, m = 1, b = 1;
        for (int k = 0; k < PAR; k++) {
            int d = s[k];
            for (int i = 1; i <= len; i++) d ^= mul(loc[i], s[k - i]);
            if (d == 0) { m++; continue; }
            int coef = mul(d, inv(b));
            int[] next = loc.clone();
            for (int i = 0; i + m <= PAR; i++) next[i + m] ^= mul(coef, prev[i]);
            if (2 * len <= k) { prev = loc; len = k + 1 - len; b = d; m = 1; } else m++;
            loc = next;
        }
        int n = msg.length, found = 0;
        int[] pos = new int[n];
        for (int p = 0; p < n; p++) if (eval(loc, EXP[(255 - p) % 255]) == 0) pos[found++] = p;
        if (found != len) throw new Exception("Bahut saare dots kharab hain, dobara photo lo");
        int[] omega = new int[PAR], deriv = new int[PAR];
        for (int i = 0; i < PAR; i++)
            for (int j = 0; i + j < PAR; j++) omega[i + j] ^= mul(s[i], loc[j]);
        for (int i = 1; i <= PAR; i += 2) deriv[i - 1] = loc[i];
        for (int k = 0; k < found; k++) {
            int p = pos[k], xi = EXP[(255 - p) % 255];
            msg[n - 1 - p] ^= mul(EXP[p], mul(eval(omega, xi), inv(eval(deriv, xi))));
        }
        if (!allZero(syndromes(msg))) throw new Exception("Dobara photo lo");
    }

    /** value[i] = brightness of cell i, region[i] = 0, 1 or 2 */
    public static byte[] decode(double[] value, int[] region) throws Exception {
        int n = value.length;
        double[] cut = new double[3];
        for (int r = 0; r < 3; r++) {
            int count = 0;
            double[] v = new double[n];
            for (int i = 0; i < n; i++) if (region[i] == r) v[count++] = value[i];
            java.util.Arrays.sort(v, 0, count);
            cut[r] = (v[count * 5 / 100] + v[count * 95 / 100]) / 2;
        }
        int total = n / 8, blocks = (total + 254) / 255, size = total / blocks;
        int[] stream = new int[blocks * size];
        for (int i = 0; i < stream.length * 8; i++) {
            int bit = value[i] < cut[region[i]] ? 1 : 0;
            bit ^= (int) (((i * 2654435761L) >> 13) & 1);
            stream[i / 8] = (stream[i / 8] << 1) | bit;
        }
        ByteArrayOutputStream data = new ByteArrayOutputStream();
        for (int b = 0; b < blocks; b++) {
            int[] msg = new int[size];
            for (int i = 0; i < size; i++) msg[i] = stream[i * blocks + b];
            correct(msg);
            for (int i = 0; i < size - PAR; i++) data.write(msg[i]);
        }
        return toOgg(data.toByteArray());
    }

    private static byte[] toOgg(byte[] d) throws Exception {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        byte[] head = {'O','p','u','s','H','e','a','d', 1, 1, 56, 1, (byte) 0x80, (byte) 0xbb, 0, 0, 0, 0, 0};
        byte[] tags = {'O','p','u','s','T','a','g','s', 4, 0, 0, 0, 'l','i','o','n', 0, 0, 0, 0};
        page(out, head, 0, 0, 2);
        page(out, tags, 1, 0, 0);
        int end = 2 + (((d[0] & 255) << 8) | (d[1] & 255)), i = 2, seq = 2;
        while (i < end) {
            int len = ((d[i] & 255) << 8) | (d[i + 1] & 255);
            byte[] p = java.util.Arrays.copyOfRange(d, i + 2, i + 2 + len);
            i += 2 + len;
            page(out, p, seq, 2880L * (seq - 1), i >= end ? 4 : 0);
            seq++;
        }
        return out.toByteArray();
    }

    private static void page(ByteArrayOutputStream out, byte[] p, int seq, long granule, int flag) {
        int segments = p.length / 255 + 1;
        java.nio.ByteBuffer b = java.nio.ByteBuffer.allocate(27 + segments + p.length)
                .order(java.nio.ByteOrder.LITTLE_ENDIAN);
        b.put(new byte[]{'O','g','g','S', 0, (byte) flag}).putLong(granule).putInt(1).putInt(seq).putInt(0);
        b.put((byte) segments);
        for (int i = 1; i < segments; i++) b.put((byte) 255);
        b.put((byte) (p.length % 255)).put(p);
        int crc = 0;
        for (byte x : b.array()) {
            crc ^= (x & 255) << 24;
            for (int k = 0; k < 8; k++) crc = (crc & 0x80000000) != 0 ? (crc << 1) ^ 0x04c11db7 : crc << 1;
        }
        b.putInt(22, crc);
        out.write(b.array(), 0, b.capacity());
    }
}
