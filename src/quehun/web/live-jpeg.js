// A browser can defer toBlob until an idle task even when the sidebar is
// visible. Give it one frame, then encode the same selected pixels directly.
// Neither path creates a file or sends anything beyond the local service.
export function jpeg(canvas, onRetry = () => {}) {
  return new Promise((resolve, reject) => {
    let done = false;
    const retry = () => {
      if (done) return;
      done = true;
      try {
        if (onRetry() === false || !canvas.width || !canvas.height) return resolve(null);
        const raw = canvas.toDataURL('image/jpeg', 0.94);
        if (!raw.startsWith('data:image/jpeg;base64,')) throw Error('图像编码失败');
        const data = raw.slice(raw.indexOf(',') + 1);
        const bytes = Uint8Array.fromBase64 ? Uint8Array.fromBase64(data)
          : Uint8Array.from(atob(data), ch => ch.charCodeAt(0));
        resolve(new Blob([bytes], {type: 'image/jpeg'}));
      } catch (error) {
        reject(error);
      }
    };
    const deadline = setTimeout(retry, 65);
    canvas.toBlob(blob => {
      clearTimeout(deadline);
      if (done) return;
      if (!blob) return retry();
      done = true;
      resolve(blob);
    }, 'image/jpeg', 0.94);
  });
}
