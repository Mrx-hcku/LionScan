package com.abhishek.lionscan;

import android.app.Activity;
import android.content.ContentValues;
import android.content.Intent;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.media.MediaPlayer;
import android.net.Uri;
import android.os.Bundle;
import android.provider.MediaStore;
import android.widget.TextView;

import org.opencv.android.OpenCVLoader;
import org.opencv.android.Utils;
import org.opencv.core.*;
import org.opencv.imgproc.Imgproc;
import org.opencv.imgproc.Moments;

import java.io.*;
import java.util.*;

public class MainActivity extends Activity {
    private static final int CAMERA = 1, GALLERY = 2;
    private TextView status;
    private Uri photo;
    private MediaPlayer player;

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        setContentView(R.layout.activity_main);
        status = findViewById(R.id.status);
        if (!OpenCVLoader.initLocal()) status.setText("OpenCV load nahi hua");
        if (state != null) photo = state.getParcelable("photo");

        findViewById(R.id.camera).setOnClickListener(v -> {
            ContentValues values = new ContentValues();
            values.put(MediaStore.Images.Media.DISPLAY_NAME, "lion_" + System.currentTimeMillis() + ".jpg");
            values.put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg");
            photo = getContentResolver().insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values);
            startActivityForResult(new Intent(MediaStore.ACTION_IMAGE_CAPTURE)
                    .putExtra(MediaStore.EXTRA_OUTPUT, photo), CAMERA);
        });
        findViewById(R.id.gallery).setOnClickListener(v -> startActivityForResult(
                new Intent(Intent.ACTION_GET_CONTENT).setType("image/*"), GALLERY));
    }

    @Override
    protected void onSaveInstanceState(Bundle state) {
        super.onSaveInstanceState(state);
        state.putParcelable("photo", photo);
    }

    @Override
    protected void onActivityResult(int request, int result, Intent data) {
        super.onActivityResult(request, result, data);
        if (result != RESULT_OK) return;
        Uri uri = request == CAMERA ? photo : data.getData();
        status.setText("Scan ho raha hai...");
        new Thread(() -> {
            try {
                byte[] ogg = scan(uri);
                runOnUiThread(() -> play(ogg));
            } catch (Exception e) {
                runOnUiThread(() -> status.setText("Fail: " + e.getMessage()));
            }
        }).start();
    }

    private void play(byte[] ogg) {
        try {
            File file = new File(getCacheDir(), "voice.ogg");
            try (FileOutputStream out = new FileOutputStream(file)) { out.write(ogg); }
            if (player != null) player.release();
            player = new MediaPlayer();
            player.setDataSource(file.getAbsolutePath());
            player.prepare();
            player.start();
            status.setText("Ho gaya!");
        } catch (IOException e) {
            status.setText("Audio fail: " + e.getMessage());
        }
    }

    private Bitmap load(Uri uri) throws IOException {
        BitmapFactory.Options o = new BitmapFactory.Options();
        o.inJustDecodeBounds = true;
        try (InputStream in = getContentResolver().openInputStream(uri)) {
            BitmapFactory.decodeStream(in, null, o);
        }
        o.inSampleSize = 1;
        while (Math.max(o.outWidth, o.outHeight) / o.inSampleSize > 4200) o.inSampleSize *= 2;
        o.inJustDecodeBounds = false;
        try (InputStream in = getContentResolver().openInputStream(uri)) {
            return BitmapFactory.decodeStream(in, null, o);
        }
    }

    private byte[] scan(Uri uri) throws Exception {
        int size, n;
        Point[] target = new Point[4];
        int[] xs, ys, region;
        try (DataInputStream in = new DataInputStream(new BufferedInputStream(getAssets().open("cells.bin")))) {
            size = in.readInt();
            n = in.readInt();
            for (int i = 0; i < 4; i++) target[i] = new Point(in.readShort(), in.readShort());
            xs = new int[n]; ys = new int[n]; region = new int[n];
            for (int i = 0; i < n; i++) {
                xs[i] = in.readShort(); ys[i] = in.readShort(); region[i] = in.readByte();
            }
        }
        Mat rgba = new Mat(), gray = new Mat(), flat = new Mat();
        Utils.bitmapToMat(load(uri), rgba);
        Imgproc.cvtColor(rgba, gray, Imgproc.COLOR_RGBA2GRAY);
        Mat h = Imgproc.getPerspectiveTransform(new MatOfPoint2f(findMarkers(gray)), new MatOfPoint2f(target));
        Imgproc.warpPerspective(gray, flat, h, new Size(size, size), Imgproc.INTER_LINEAR,
                Core.BORDER_CONSTANT, new Scalar(255));
        byte[] pixels = new byte[size * size];
        flat.get(0, 0, pixels);
        double[] value = new double[n];
        for (int i = 0; i < n; i++) {
            int sum = 0;
            for (int y = ys[i] - 3; y <= ys[i] + 3; y++)
                for (int x = xs[i] - 3; x <= xs[i] + 3; x++) sum += pixels[y * size + x] & 255;
            value[i] = sum / 49.0;
        }
        return Decoder.decode(value, region);
    }

    private static final class Marker {
        double area, core;
        Point centre;
    }

    private static Point centre(MatOfPoint c) {
        Moments m = Imgproc.moments(c);
        return m.m00 == 0 ? null : new Point(m.m10 / m.m00, m.m01 / m.m00);
    }

    private static Point[] findMarkers(Mat gray) throws Exception {
        Mat th = new Mat(), tree = new Mat();
        int block = (Math.min(gray.rows(), gray.cols()) / 8) | 1;
        Imgproc.adaptiveThreshold(gray, th, 255, Imgproc.ADAPTIVE_THRESH_MEAN_C,
                Imgproc.THRESH_BINARY_INV, block, 10);
        List<MatOfPoint> cs = new ArrayList<>();
        Imgproc.findContours(th, cs, tree, Imgproc.RETR_TREE, Imgproc.CHAIN_APPROX_SIMPLE);
        List<Marker> found = new ArrayList<>();
        for (int i = 0; i < cs.size(); i++) {
            MatOfPoint c = cs.get(i);
            double area = Imgproc.contourArea(c);
            if (area < 100 || c.rows() < 8) continue;
            int hole = (int) tree.get(0, i)[2];
            if (hole < 0) continue;
            int core = (int) tree.get(0, hole)[2];
            if (core < 0) continue;
            MatOfInt hull = new MatOfInt();
            Imgproc.convexHull(c, hull);
            Point[] all = c.toArray();
            int[] index = hull.toArray();
            Point[] outline = new Point[index.length];
            for (int k = 0; k < index.length; k++) outline[k] = all[index[k]];
            if (area / (Imgproc.contourArea(new MatOfPoint(outline)) + 1) < .9) continue;
            Point p = centre(c), q = centre(cs.get(core));
            double ratio = Imgproc.contourArea(cs.get(hole)) / area;
            if (p == null || q == null || Math.hypot(p.x - q.x, p.y - q.y) >= .15 * Math.sqrt(area)
                    || ratio <= .35 || ratio >= .65) continue;
            Marker m = new Marker();
            m.area = area;
            m.centre = p;
            m.core = Imgproc.contourArea(cs.get(core)) / area;
            found.add(m);
        }
        if (found.size() < 4) throw new Exception("4 gole nahi mile");
        found.sort((a, b) -> Double.compare(b.area, a.area));
        List<Marker> four = new ArrayList<>(found.subList(0, 4));
        double cx = 0, cy = 0;
        for (Marker m : four) { cx += m.centre.x / 4; cy += m.centre.y / 4; }
        final double mx = cx, my = cy;
        four.sort(Comparator.comparingDouble(m -> Math.atan2(m.centre.y - my, m.centre.x - mx)));
        int start = 0;
        for (int i = 1; i < 4; i++) if (four.get(i).core > four.get(start).core) start = i;
        Point[] out = new Point[4];
        for (int i = 0; i < 4; i++) out[i] = four.get((start + i) % 4).centre;
        return out;
    }
}
