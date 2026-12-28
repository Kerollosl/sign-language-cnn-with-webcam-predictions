// Finds one hand in a video frame with MediaPipe and returns its 21 landmarks.
import { FilesetResolver, HandLandmarker } from '../vendor/mediapipe/vision_bundle.mjs';
import { loadBytes } from './bytes.js';

const vendor = new URL('../vendor/mediapipe/', import.meta.url);

export async function createTracker() {
  const files = {
    wasmLoaderPath: new URL('vision_wasm_internal.js', vendor).href,
    wasmBinaryPath: new URL('vision_wasm_internal.wasm', vendor).href,
  };
  const model = await loadBytes(new URL('hand_landmarker.task', vendor).href);
  const open = (delegate) => HandLandmarker.createFromOptions(files, {
    baseOptions: { modelAssetBuffer: model.slice(), delegate },
    runningMode: 'VIDEO',
    numHands: 1,
  });
  let landmarker;
  try { landmarker = await open('GPU'); } catch { landmarker = await open('CPU'); }

  return {
    find(source, width, height, time) {
      const found = landmarker.detectForVideo(source, time);
      const hand = found.landmarks?.[0];
      if (!hand) return null;
      const aspect = width / height;
      return {
        drawn: hand, // 0..1 within the frame, for the overlay
        points: hand.map((p) => [p.x * aspect, p.y, p.z * aspect]), // one shared scale, for the model
        label: found.handedness?.[0]?.[0]?.categoryName,
      };
    },
    close: () => landmarker.close(),
  };
}
