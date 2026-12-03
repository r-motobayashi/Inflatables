// Share one WebGL renderer between the gallery's 2D canvases. Each card
// keeps its own camera and last rendered frame, regardless of gallery size.
function mountCandidateGallery(THREE, gallery, geometries, views) {
    const panels = Array.from(gallery.querySelectorAll("canvas"));
    let renderer;
    try {
        renderer = new THREE.WebGLRenderer({antialias: true});
    } catch (error) {
        gallery.querySelector("[data-webgl-error]").hidden = false;
        return;
    }
    const {width, height} = panels[0];
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(width, height, false);

    const radians = Math.PI / 180;
    const halfHeight = 1.45;
    const halfWidth = halfHeight * width / height;
    const geometryCache = new Map();
    const materials = new Map();
    const scenes = new Map();

    function decode(data, ArrayType) {
        return new ArrayType(Uint8Array.from(atob(data), char => char.charCodeAt(0)).buffer);
    }

    function geometryFor(id) {
        if (!geometryCache.has(id)) {
            const {positions, indices} = geometries[id];
            const geometry = new THREE.BufferGeometry();
            const setAttribute = geometry.setAttribute || geometry.addAttribute;
            setAttribute.call(geometry, "position", new THREE.BufferAttribute(decode(positions, Float32Array), 3));
            geometry.setIndex(new THREE.BufferAttribute(decode(indices, Uint32Array), 1));
            geometry.computeVertexNormals();
            geometryCache.set(id, geometry);
        }
        return geometryCache.get(id);
    }

    function materialFor(color, opacity) {
        const key = `${color}/${opacity}`;
        if (!materials.has(key)) {
            materials.set(key, new THREE.MeshLambertMaterial({
                color, opacity, side: THREE.DoubleSide,
                transparent: opacity < 1, depthWrite: opacity === 1,
            }));
        }
        return materials.get(key);
    }

    function draw(panel, index, view) {
        if (!scenes.has(panel)) {
            const scene = new THREE.Scene();
            scene.background = new THREE.Color("#fafafa");
            scene.add(new THREE.AmbientLight("#ffffff", .68));
            const light = new THREE.DirectionalLight("#ffffff", .5);
            light.position.set(.25, -.7, .67);
            scene.add(light);
            for (const [geometry, color, opacity] of views[index]) {
                scene.add(new THREE.Mesh(geometryFor(geometry), materialFor(color, opacity)));
            }
            scenes.set(panel, scene);
        }
        const camera = view.camera;
        const radial = 6 * Math.cos(view.elevation);
        camera.position.set(radial * Math.cos(view.azimuth), radial * Math.sin(view.azimuth),
                            6 * Math.sin(view.elevation));
        camera.lookAt(0, 0, 0);
        renderer.render(scenes.get(panel), camera);
        const {width, height} = renderer.domElement;
        if (panel.width !== width) panel.width = width;
        if (panel.height !== height) panel.height = height;
        panel.getContext("2d").drawImage(renderer.domElement, 0, 0);
    }

    const pending = new Map();
    let frame = null;
    function schedule(panel, index, view) {
        pending.set(panel, [index, view]);
        if (frame === null) {
            frame = requestAnimationFrame(() => {
                frame = null;
                for (const [panel, [index, view]] of pending) {
                    draw(panel, index, view);
                }
                pending.clear();
            });
        }
    }

    const states = panels.map(() => {
        const camera = new THREE.OrthographicCamera(-halfWidth, halfWidth, halfHeight, -halfHeight, .1, 20);
        camera.up.set(0, 0, 1);
        return {camera, azimuth: -55 * radians, elevation: 24 * radians};
    });
    const indexByPanel = new Map(panels.map((panel, index) => [panel, index]));
    const visible = new IntersectionObserver(entries => {
        for (const {target, isIntersecting} of entries) {
            if (!isIntersecting) continue;
            const index = indexByPanel.get(target);
            schedule(target, index, states[index]);
            visible.unobserve(target);
        }
    });

    panels.forEach((panel, index) => {
        const view = states[index];
        let drag = null;
        visible.observe(panel);
        panel.addEventListener("pointerdown", event => {
            if (event.button !== 0 || drag !== null) return;
            panel.setPointerCapture(event.pointerId);
            drag = {id: event.pointerId, x: event.clientX, y: event.clientY};
        });
        panel.addEventListener("pointermove", event => {
            if (drag === null || drag.id !== event.pointerId) return;
            const sensitivity = Math.PI / panel.clientHeight;
            view.azimuth -= (event.clientX - drag.x) * sensitivity;
            const elevation = view.elevation + (event.clientY - drag.y) * sensitivity;
            const limit = 89.9 * radians;
            view.elevation = Math.max(-limit, Math.min(limit, elevation));
            drag.x = event.clientX;
            drag.y = event.clientY;
            schedule(panel, index, view);
        });
        panel.addEventListener("lostpointercapture", () => { drag = null; });
    });

    const removed = new MutationObserver(() => {
        if (gallery.isConnected) return;
        removed.disconnect();
        visible.disconnect();
        if (frame !== null) cancelAnimationFrame(frame);
        for (const geometry of geometryCache.values()) geometry.dispose();
        for (const material of materials.values()) material.dispose();
        renderer.dispose();
        renderer.forceContextLoss();
    });
    removed.observe(document.body, {childList: true, subtree: true});
}
