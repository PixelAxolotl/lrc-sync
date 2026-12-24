const { test } = require("node:test");
const assert = require("node:assert/strict");
const vm = require("node:vm");
const fs = require("node:fs");

function ui() {
    const elements = {};
    const frames = new Map();
    let id = 0;
    const context = {
        document: {
            addEventListener() {},
            getElementById(key) {
                return elements[key] ??= {
                    style: {}, value: "",
                    addEventListener(event, fn) { this[event] = fn; },
                };
            },
        },
        window: { addEventListener() {} },
        performance,
        requestAnimationFrame(fn) { frames.set(++id, fn); return id; },
        cancelAnimationFrame(id) { frames.delete(id); },
    };
    vm.runInNewContext(fs.readFileSync(`${__dirname}/../static/app.js`, "utf8"), context);
    return { context, elements, frames };
}

test("unchanged progress needs no animation frames", () => {
    const { context, elements, frames } = ui();
    context.showProgress(0, "Starting");
    context.showProgress(0, "Waiting");
    assert.equal(elements.progressLabel.textContent, "Waiting (0%)");
    assert.equal(frames.size, 0);
});

test("rapid edits share one check and publishing checks immediately", () => {
    const { context, elements, frames } = ui();
    const box = elements.lrclibLrc;
    box.input();
    box.value = "[00:10]a\n[00:10]b";
    box.input();
    assert.equal(frames.size, 1);
    assert.match(context.updateLrcIssues(), /duplicates line 2/);
    assert.equal(elements.lrclibPublishBtn.disabled, true);
    assert.equal(frames.size, 0);
});

test("the next frame validates the latest text", () => {
    const { elements, frames } = ui();
    const box = elements.lrclibLrc;
    box.input();
    box.value = "[00:15]a\n[00:10]b";
    box.input();
    frames.values().next().value();
    assert.match(elements.lrclibIssues.textContent, /out of order line 2/);
    assert.equal(elements.lrclibPublishBtn.disabled, true);
});
