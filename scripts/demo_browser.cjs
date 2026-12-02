const { chromium, expect } = require("playwright/test");
const fs = require("node:fs"),
  path = require("node:path");
const output = process.env.QA_OUTPUT || ".qa/browser";
fs.mkdirSync(output, { recursive: true });
(async () => {
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  const context = await browser.newContext({
      viewport: { width: 1536, height: 1000 },
    }),
    page = await context.newPage(),
    errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text());
  });
  try {
    await page.goto(process.env.DEMO_URL || "http://127.0.0.1:5091/");
    await expect(page).toHaveTitle("VisionFlow · YOLO + CLIP");
    await expect(page.locator("#stat-one")).toHaveText("1");
    await expect(page.locator("#details")).toContainText("cat");
    await expect(page.locator("#details")).toContainText("CLIP");
    await page.getByLabel("Использовать метку CLIP", { exact: true }).uncheck();
    await expect(page.locator("#stat-two")).toHaveText("YOLO");
    await page.locator("#confidence").focus();
    await page.locator("#confidence").press("End");
    await expect(page.locator("#stat-one")).toHaveText("0");
    await page.locator("#confidence").press("Home");
    await page.locator("#confidence").press("ArrowRight");
    await page.locator("#confidence").press("ArrowRight");
    await page.getByLabel("Использовать метку CLIP", { exact: true }).check();
    await page.getByLabel("Показать разметку", { exact: true }).uncheck();
    await page.getByLabel("Показать разметку", { exact: true }).check();
    await page.screenshot({
      path: path.join(output, "model-desktop.png"),
      fullPage: true,
    });
    await page
      .getByRole("button", { name: "Трекинг объектов", exact: false })
      .click();
    await expect(page.locator("#mode-badge")).toHaveText("Синтетика");
    await page.locator("#frame").focus();
    await page.locator("#frame").press("End");
    await expect(page.locator("#stat-two")).toHaveText("1");
    await page.getByRole("button", { name: "Сначала", exact: true }).click();
    await expect(page.locator("#stat-two")).toHaveText("0");
    await page
      .getByRole("button", { name: /Кадр \d+: пересечение down/ })
      .click();
    await expect(page.locator("#stat-two")).toHaveText("1");
    await page.getByRole("button", { name: "Сначала", exact: true }).click();
    await page
      .getByRole("button", { name: "Воспроизвести", exact: true })
      .click();
    await expect(page.locator("#frame-value")).toHaveText("90 / 90", {
      timeout: 12000,
    });
    await expect(page.locator("#stat-two")).toHaveText("1");
    await expect(page.locator("#download")).toHaveAttribute(
      "href",
      "./assets/tracking-result.json",
    );
    await page.setViewportSize({ width: 390, height: 844 });
    if (
      !(await page.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth,
      ))
    )
      throw Error("Mobile overflow");
    await page.screenshot({
      path: path.join(output, "tracking-mobile.png"),
      fullPage: true,
    });
    await page
      .getByRole("button", { name: "YOLO + CLIP", exact: false })
      .click();
    await expect(page.locator("#stat-one")).toHaveText("1");
    await expect(page.locator("#download")).toHaveAttribute(
      "href",
      "./assets/model-result.json",
    );
    const downloadPromise = page.waitForEvent("download");
    await page.locator("#download").click();
    const download = await downloadPromise;
    const downloaded = JSON.parse(
      fs.readFileSync(await download.path(), "utf8"),
    );
    if (
      downloaded.mode !== "recorded-model" ||
      !downloaded.result.detections.length
    )
      throw Error("Downloaded evidence is invalid");
    if (errors.length) throw Error(JSON.stringify(errors));
    const result = {
      passed: true,
      url: page.url(),
      checks: [
        "recorded real models",
        "CLIP switch",
        "detector threshold",
        "annotation toggle",
        "replay seek",
        "event navigation",
        "playback",
        "counter reset",
        "mobile layout",
        "downloaded JSON",
      ],
      viewports: ["1536x1000", "390x844"],
      consoleErrors: errors,
    };
    fs.writeFileSync(
      path.join(output, "result.json"),
      JSON.stringify(result, null, 2),
    );
    console.log(JSON.stringify(result));
  } catch (e) {
    await page.screenshot({
      path: path.join(output, "failure.png"),
      fullPage: true,
    });
    console.error(e);
    process.exitCode = 1;
  } finally {
    await browser.close();
  }
})();
