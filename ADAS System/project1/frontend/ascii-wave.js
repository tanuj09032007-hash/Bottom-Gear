/**
 * ASCII Wave Background Animation
 * Renders a sine-wave pattern of ASCII characters on a full-page canvas.
 */
(function () {
    const canvas = document.getElementById('ascii-wave-canvas');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');

    // Characters used for the wave — lighter to denser
    const chars = '    .  :  - = + * # % @';
    const fontSize = 18;
    let cols, rows;

    function resize() {
        canvas.width = window.innerWidth;
        canvas.height = window.innerHeight;
        cols = Math.floor(canvas.width / (fontSize * 0.6));
        rows = Math.floor(canvas.height / fontSize);
    }
    resize();
    window.addEventListener('resize', resize);

    let t = 0;

    function draw() {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        ctx.font = `${fontSize}px 'JetBrains Mono', monospace`;
        ctx.fillStyle = 'rgba(255, 255, 255, 0.05)';

        for (let y = 0; y < rows; y++) {
            for (let x = 0; x < cols; x++) {
                // Create a flowing sine wave pattern
                const wave1 = Math.sin((x * 0.04) + (y * 0.06) + t * 0.8);
                const wave2 = Math.sin((x * 0.02) - (y * 0.03) + t * 0.5);
                const wave3 = Math.cos((x * 0.03) + (y * 0.04) - t * 0.6);
                const combined = (wave1 + wave2 + wave3) / 3;

                // Map -1..1 to char index
                const normalized = (combined + 1) / 2;
                const charIdx = Math.floor(normalized * (chars.length - 1));

                const px = x * fontSize * 0.6;
                const py = y * fontSize;
                ctx.fillText(chars[charIdx], px, py);
            }
        }

        t += 0.012;
        requestAnimationFrame(draw);
    }

    draw();
})();
