/* Geometry subset of https://github.com/wheresryan22/anatomy (kit/iso-kit.mjs).
MIT License

Copyright (c) 2026 Ryan

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

window.HilbertIso = (() => {
  "use strict";
  const AZIMUTH = 45;
  const ELEVATION = 30;
  const SHADES = 4;
  const RADIANS = Math.PI / 180;
  const UNIT = Math.sqrt(1.6);
  function cameraOf({ scale, azimuth = AZIMUTH, elevation = ELEVATION }) {
      const a = azimuth * RADIANS;
      const e = elevation * RADIANS;
      return { sinA: Math.sin(a), cosA: Math.cos(a), sinE: Math.sin(e), cosE: Math.cos(e), k: scale * UNIT };
  }
  function iso([x, y, z], projection) {
      const { origin } = projection;
      const { sinA, cosA, sinE, cosE, k } = cameraOf(projection);
      return [origin[0] + (x * sinA - y * cosA) * k, origin[1] + ((x * cosA + y * sinA) * sinE - z * cosE) * k];
  }
  function towardViewer(projection) {
      const { sinA, cosA } = cameraOf(projection);
      return [cosA, sinA];
  }
  function depthOf([x, y, z], projection) {
      const { sinA, cosA, sinE, cosE } = cameraOf(projection);
      return (x * cosA + y * sinA) * cosE + z * sinE;
  }
  const tenth = (value) => {
      const text = (Math.round(value * 10) / 10).toFixed(1).replace(/\.0$/, "");
      return text === "-0" ? "0" : text;
  };
  function pathOf(points, closed = false) {
      if (!points.length)
          return "";
      return points.map(([x, y], at) => `${at ? "L" : "M"}${tenth(x)} ${tenth(y)}`).join("") + (closed ? "Z" : "");
  }
  const joinPaths = (paths) => paths.filter(Boolean).join("");
  function roundedPlan({ x, y, w, d, r }, steps = 8) {
      const radius = Math.max(0, Math.min(r, w / 2, d / 2));
      const corners = [
          [x + w - radius, y + radius, -90],
          [x + w - radius, y + d - radius, 0],
          [x + radius, y + d - radius, 90],
          [x + radius, y + radius, 180],
      ];
      const out = [];
      for (const [cx, cy, start] of corners) {
          const count = radius > 0 ? steps : 0;
          for (let step = 0; step <= count; step++) {
              const angle = (start + (count ? (90 * step) / count : 45)) * RADIANS;
              out.push([cx + radius * Math.cos(angle), cy + radius * Math.sin(angle)]);
          }
      }
      return out;
  }
  function signedArea(points) {
      let area = 0;
      for (let index = 0; index < points.length; index++) {
          const [ax, ay] = points[index];
          const [bx, by] = points[(index + 1) % points.length];
          area += ax * by - bx * ay;
      }
      return area / 2;
  }
  const oriented = (points) => (signedArea(points) < 0 ? [...points].reverse() : points);
  function convexHull(points) {
      const sorted = [...points].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
      if (sorted.length < 3)
          return sorted;
      const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
      const lower = [];
      for (const point of sorted) {
          while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], point) <= 0)
              lower.pop();
          lower.push(point);
      }
      const upper = [];
      for (let index = sorted.length - 1; index >= 0; index--) {
          const point = sorted[index];
          while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], point) <= 0)
              upper.pop();
          upper.push(point);
      }
      return [...lower.slice(0, -1), ...upper.slice(0, -1)];
  }
  function runsOf(flags, want) {
      const count = flags.length;
      const runs = [];
      const start = flags.findIndex((flag, index) => flag !== flags[(index + count - 1) % count]);
      if (start < 0)
          return flags[0] === want ? [Array.from({ length: count + 1 }, (_, index) => index % count)] : [];
      let run = null;
      for (let step = 0; step < count; step++) {
          const index = (start + step) % count;
          if (flags[index] === want) {
              if (!run)
                  run = [index];
              run.push((index + 1) % count);
          }
          else if (run) {
              runs.push(run);
              run = null;
          }
      }
      if (run)
          runs.push(run);
      return runs;
  }
  function extrude(ring, z, height, projection, options = {}) {
      const convex = options.convex ?? true;
      const count = ring.length;
      const counter = signedArea(ring) > 0;
      const [vx, vy] = towardViewer(projection);
      const { sinA, cosA } = cameraOf(projection);
      const normals = ring.map(([ax, ay], index) => {
          const [bx, by] = ring[(index + 1) % count];
          const dx = bx - ax;
          const dy = by - ay;
          const length = Math.hypot(dx, dy) || 1;
          return (counter ? [dy / length, -dx / length] : [-dy / length, dx / length]);
      });
      const facing = normals.map(([nx, ny]) => nx * vx + ny * vy > 1e-9);
      const top = ring.map(([x, y]) => iso([x, y, z + height], projection));
      const bottom = ring.map(([x, y]) => iso([x, y, z], projection));
      const outline = [];
      const crease = [];
      for (const run of runsOf(facing, false))
          outline.push(pathOf(run.map((index) => top[index])));
      for (const run of runsOf(facing, true)) {
          crease.push(pathOf(run.map((index) => top[index])));
          if (height > 0)
              outline.push(pathOf(run.map((index) => bottom[index])));
      }
      if (height > 0) {
          for (let index = 0; index < count; index++) {
              if (facing[(index + count - 1) % count] !== facing[index])
                  outline.push(pathOf([top[index], bottom[index]]));
          }
      }
      let fill;
      if (convex) {
          fill = pathOf(convexHull([...top, ...bottom]), true);
      }
      else {
          const parts = [pathOf(oriented(top), true), pathOf(oriented(bottom), true)];
          for (let index = 0; index < count; index++) {
              if (!facing[index])
                  continue;
              const next = (index + 1) % count;
              parts.push(pathOf(oriented([top[index], top[next], bottom[next], bottom[index]]), true));
          }
          fill = parts.join("");
      }
      const buckets = Array.from({ length: SHADES }, () => []);
      if (height > 0) {
          const [lx, ly] = [-sinA, cosA];
          for (let index = 0; index < count; index++) {
              if (!facing[index])
                  continue;
              const [nx, ny] = normals[index];
              const lit = (nx * lx + ny * ly + 1) / 2;
              const shade = Math.min(SHADES - 1, Math.max(0, Math.floor(lit * SHADES)));
              const next = (index + 1) % count;
              buckets[shade].push(pathOf(oriented([top[index], top[next], bottom[next], bottom[index]]), true));
          }
      }
      let bevel;
      if (options.bevel && options.bevel > 0) {
          const by = options.bevel;
          const inset = ring.map(([x, y], index) => {
              const [ax, ay] = normals[(index + count - 1) % count];
              const [bx, by2] = normals[index];
              const mx = ax + bx;
              const my = ay + by2;
              const length = Math.hypot(mx, my) || 1;
              return [x - (mx / length) * by, y - (my / length) * by];
          });
          const insetTop = inset.map(([x, y]) => iso([x, y, z + height], projection));
          bevel = runsOf(facing, true)
              .map((run) => pathOf([top[run[0]], ...run.slice(1, -1).map((index) => insetTop[index]), top[run[run.length - 1]]]))
              .join("");
      }
      return {
          fill,
          outline: outline.join(""),
          crease: crease.join(""),
          top: pathOf(oriented(top), true),
          shades: buckets.map((paths) => paths.join("")),
          bevel,
      };
  }
  const ringOf = (plan, steps = 8) => roundedPlan(plan, steps);
  function slabOf(plan, z, height, projection, steps = 8, bevel = 0) {
      return extrude(ringOf(plan, steps), z, height, projection, { convex: true, bevel });
  }
  const insetPlan = ({ x, y, w, d, r }, by) => ({ x: x + by, y: y + by, w: w - by * 2, d: d - by * 2, r: Math.max(0, r - by) });
  function onTop(points, z, projection, closed = false) {
      return pathOf(points.map(([x, y]) => iso([x, y, z], projection)), closed);
  }
  const planOutline = (plan, z, projection, steps = 8) => onTop(ringOf(plan, steps), z, projection, true);
  function boxCorners({ x, y, w, d }, z0, z1) {
      const out = [];
      for (const px of [x, x + w])
          for (const py of [y, y + d])
              for (const z of [z0, z1])
                  out.push([px, py, z]);
      return out;
  }
  function fitProjection(points, width, height, { pad = 24, headroom = 0, azimuth = AZIMUTH, elevation = ELEVATION } = {}) {
      const unit = { origin: [0, 0], scale: 1, azimuth, elevation };
      const flat = points.map((point) => iso(point, unit));
      const xs = flat.map(([x]) => x);
      const ys = flat.map(([, y]) => y);
      const left = Math.min(...xs);
      const right = Math.max(...xs);
      const up = Math.min(...ys);
      const down = Math.max(...ys);
      const scale = Math.min((width - pad * 2) / (right - left), (height - pad * 2 - headroom) / (down - up));
      return {
          origin: [width / 2 - ((left + right) / 2) * scale, headroom + (height - headroom) / 2 - ((up + down) / 2) * scale],
          scale,
          azimuth,
          elevation,
      };
  }
  const escape = (text) => text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  const attrs = (pairs) => Object.entries(pairs)
      .filter(([, value]) => value !== undefined && value !== false)
      .map(([key, value]) => ` ${key}="${escape(String(value))}"`)
      .join("");
  function solidSvg(paths, { tone = "hi", crease = "faint", halo = false, lit = false, flat = false, className, inner = "" } = {}) {
      const parts = [];
      if (halo)
          parts.push(`<path class="iso-halo" d="${paths.fill}"/>`);
      parts.push(`<path class="iso-fill" d="${paths.fill}"/>`);
      if (!flat) {
          paths.shades.forEach((d, shade) => {
              if (d)
                  parts.push(`<path class="iso-shade" data-shade="${shade}" d="${d}"/>`);
          });
          parts.push(`<path class="iso-top" d="${paths.top}"/>`);
      }
      if (crease !== "none" && paths.crease)
          parts.push(`<path class="iso-line iso-crease" data-tone="${crease}" d="${paths.crease}"/>`);
      if (crease !== "none" && paths.bevel)
          parts.push(`<path class="iso-line iso-bevel" data-tone="${crease}" d="${paths.bevel}"/>`);
      if (inner)
          parts.push(inner);
      parts.push(`<path class="iso-line iso-edge" data-tone="${tone}" d="${paths.outline}"/>`);
      return `<g${attrs({ class: className ? `iso-solid ${className}` : "iso-solid", "data-lit": lit ? "" : undefined, "data-seamless": paths.seamless ? "" : undefined })}>${parts.join("")}</g>`;
  }
  return { iso, depthOf, slabOf, insetPlan, planOutline, boxCorners, fitProjection, solidSvg };
})();
