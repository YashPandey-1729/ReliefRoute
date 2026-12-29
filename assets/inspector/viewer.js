export default function ({ parentElement, data, setTriggerValue }) {
    const find = selector => parentElement.querySelector(selector);
    const surface = find(".surface");
    const source = find(".source");
    const lens = find(".lens");
    const dialog = find("dialog");
    const viewport = find(".viewport");
    const detail = find(".detail");
    const mini = find(".mini");
    const bounds = find(".bounds");
    const choose = find(".choose");
    const listeners = new AbortController();
    const on = (element, event, fn) => element.addEventListener(event, fn, {signal: listeners.signal});
    const clamp = (v, low = 0, high = 1) => Math.max(low, Math.min(high, v));
    const levels = [1, 2, 3, 4, 6, 8];
    let level = 2;
    let focus = {x: 0.5, y: 0.5};
    let lastDrag = null;
    let drawnWidth = 1;
    let drawnHeight = 1;

    function relative(event, element) {
        const rect = element.getBoundingClientRect();
        return {x: clamp((event.clientX - rect.left) / rect.width),
                y: clamp((event.clientY - rect.top) / rect.height)};
    }
    function pixel(point) {
        return {x: Math.min(source.naturalWidth - 1, Math.floor(point.x * source.naturalWidth)),
                y: Math.min(source.naturalHeight - 1, Math.floor(point.y * source.naturalHeight))};
    }
    function placePoint(point) {
        setTriggerValue("point", {...pixel(point), width: source.naturalWidth,
            height: source.naturalHeight, time: Date.now()});
    }
    function paintDetail() {
        if (!dialog.open || !source.naturalWidth) return;
        const w = viewport.clientWidth, h = viewport.clientHeight;
        const fit = Math.min(w / source.naturalWidth, h / source.naturalHeight);
        drawnWidth = source.naturalWidth * fit * levels[level];
        drawnHeight = source.naturalHeight * fit * levels[level];
        const offset = (size, drawn, center) => drawn <= size ? (size - drawn) / 2 :
            clamp(size / 2 - center * drawn, size - drawn, 0);
        const left = offset(w, drawnWidth, focus.x), top = offset(h, drawnHeight, focus.y);
        detail.style.width = drawnWidth + "px";
        detail.style.height = drawnHeight + "px";
        detail.style.transform = "translate(" + left + "px," + top + "px)";
        const cross = find(".crosshair");
        cross.style.left = (left + focus.x * drawnWidth) + "px";
        cross.style.top = (top + focus.y * drawnHeight) + "px";
        cross.style.right = cross.style.bottom = "auto";
        Object.assign(bounds.style, {
            left: 100 * clamp(-left / drawnWidth) + "%", top: 100 * clamp(-top / drawnHeight) + "%",
            width: 100 * Math.min(1, w / drawnWidth) + "%", height: 100 * Math.min(1, h / drawnHeight) + "%"
        });
        const point = pixel(focus);
        find(".position").textContent = "X " + point.x + "  ·  Y " + point.y;
        find(".level").textContent = levels[level] + "×";
        find(".minus").disabled = level === 0;
        find(".plus").disabled = level === levels.length - 1;
    }
    function openDetail(point) {
        if (!source.naturalWidth) return;
        focus = point;
        level = 2;
        lens.hidden = true;
        detail.src = mini.querySelector("img").src = data.src;
        dialog.showModal();
        viewport.focus({preventScroll: true});
        paintDetail();
    }
    function moveFocus(x, y) {
        focus = {x: clamp(x), y: clamp(y)};
        paintDetail();
    }

    const pointMode = Boolean(data.pointLabel);
    const action = pointMode ? data.pointLabel : "Enlarge";
    source.alt = data.title;
    surface.setAttribute("aria-label", action + " · " + data.title);
    surface.style.cursor = pointMode ? "crosshair" : "zoom-in";
    const hasHover = matchMedia("(any-hover: hover)").matches;
    find(".hint").textContent = pointMode ? "Select a point or enlarge for precision" :
        (hasHover ? "Hover to magnify · Click for detail" : "Tap the image for detail");
    find("h2").textContent = data.title;
    choose.hidden = !pointMode;
    choose.textContent = data.pointLabel || "";
    if (data.pixelated) {
        for (const element of [source, lens, detail]) element.style.imageRendering = "pixelated";
    }
    function sizeSurface() {
        if (source.naturalHeight) surface.style.width =
            "min(100%, calc(var(--rr-image-height, 66vh) * " + (source.naturalWidth / source.naturalHeight) + "))";
    }
    on(source, "load", sizeSurface);
    source.src = data.src;
    sizeSurface();
    on(surface, "pointermove", event => {
        if (event.pointerType === "touch" || dialog.open || !source.naturalWidth) return;
        const p = relative(event, source);
        const w = source.clientWidth, h = source.clientHeight;
        const diameter = Math.min(158, w * .54, h * .65);
        if (diameter < 16) return;
        if (lens.hidden) lens.style.backgroundImage = 'url("' + data.src + '")';
        lens.hidden = false;
        Object.assign(lens.style, {
            width: diameter + "px", height: diameter + "px",
            left: clamp(p.x * w - diameter / 2, 0, w - diameter) + "px",
            top: clamp(p.y * h - diameter / 2, 0, h - diameter) + "px",
            backgroundSize: (w * 3) + "px " + (h * 3) + "px",
            backgroundPosition: (diameter / 2 - 2 - p.x * w * 3) + "px " + (diameter / 2 - 2 - p.y * h * 3) + "px"
        });
    });
    on(surface, "pointerleave", () => { lens.hidden = true; });
    on(surface, "click", event => {
        if (!source.naturalWidth) return;
        // Keyboard activation opens the overview so arrow keys can select the exact pixel.
        if (!event.detail) return openDetail({x: .5, y: .5});
        const p = relative(event, source);
        if (pointMode) placePoint(p);
        else openDetail(p);
    });
    on(find(".expand"), "click", () => openDetail({x: .5, y: .5}));
    on(find(".close"), "click", () => dialog.close());
    on(dialog, "click", event => { if (event.target === dialog) dialog.close(); });
    on(choose, "click", () => { dialog.close(); placePoint(focus); });
    function zoom(delta) {
        level = clamp(level + delta, 0, levels.length - 1);
        paintDetail();
    }
    on(find(".minus"), "click", () => zoom(-1));
    on(find(".plus"), "click", () => zoom(1));
    on(viewport, "keydown", event => {
        const moves = {ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1]};
        const step = event.shiftKey ? 10 : 1;
        if (moves[event.key]) {
            const [dx, dy] = moves[event.key];
            moveFocus(focus.x + dx * step / source.naturalWidth, focus.y + dy * step / source.naturalHeight);
        } else if (event.key === "+" || event.key === "=") zoom(1);
        else if (event.key === "-") zoom(-1);
        else return;
        event.preventDefault();
    });
    on(viewport, "pointerdown", event => {
        if (!event.isPrimary || event.button !== 0) return;
        viewport.setPointerCapture(event.pointerId);
        lastDrag = {x: event.clientX, y: event.clientY};
    });
    on(viewport, "pointermove", event => {
        if (!lastDrag || !event.isPrimary) return;
        moveFocus(focus.x + (lastDrag.x - event.clientX) / drawnWidth,
                  focus.y + (lastDrag.y - event.clientY) / drawnHeight);
        lastDrag = {x: event.clientX, y: event.clientY};
    });
    on(viewport, "lostpointercapture", () => { lastDrag = null; });
    function navigate(event) {
        const p = relative(event, mini);
        moveFocus(p.x, p.y);
    }
    on(mini, "pointerdown", event => { mini.setPointerCapture(event.pointerId); navigate(event); });
    on(mini, "pointermove", event => {
        if (event.pointerType !== "touch" || mini.hasPointerCapture(event.pointerId)) navigate(event);
    });
    const observer = new ResizeObserver(paintDetail);
    observer.observe(viewport);
    return () => {
        observer.disconnect();
        listeners.abort();
        if (dialog.open) dialog.close();
    };
}
