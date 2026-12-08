import { expect, test } from "@playwright/test";
import { GAUGE_NAME, NOT_A_PHOTO, PHOTO_ONE, withExifOrientation6 } from "./photos";

test.describe("Analyze a photo", () => {
  // The API allows 6 uploads a minute (see search.spec.ts) and the suite already uses all 6, so this
  // one upload is a phone photo with an EXIF rotation (orientation 6): the page must show it upright.
  test("shows the gauge and a plain-language headline for an uploaded photo, upright when rotated by EXIF", async ({ page }) => {
    await page.goto("/");
    await page.getByLabel(/Choose a road photo/).setInputFiles(withExifOrientation6(PHOTO_ONE));

    await expect(page.getByRole("img", { name: GAUGE_NAME })).toBeVisible({ timeout: 30_000 });
    const headline = page.getByRole("region", { name: "Result" }).getByRole("heading", { level: 2 });
    await expect(headline).toHaveText(/\S/);

    const photo = page.locator(".photo-frame img").first();
    await expect(photo).toBeVisible();
    await expect.poll(() => photo.evaluate((img: HTMLImageElement) => img.complete && img.naturalHeight > 0)).toBe(true);
    const shown = await photo.boundingBox();
    const overlay = await page.locator(".photo-frame svg").first().boundingBox();
    if (!shown || !overlay) throw new Error("the photo or its overlay is not on the page");
    expect(shown.height).toBeGreaterThan(shown.width);
    const photoRatio = shown.width / shown.height;
    expect(Math.abs(overlay.width / overlay.height - photoRatio) / photoRatio).toBeLessThan(0.02);
  });

  test("rejects a file that is not a JPEG or PNG without calling the API", async ({ page }) => {
    const apiCalls: string[] = [];
    page.on("request", (request) => {
      const path = new URL(request.url()).pathname;
      // The demo-mode banner asks /api/health on every page; that is not a photo upload.
      if (path.startsWith("/api/") && path !== "/api/health") apiCalls.push(request.url());
    });
    await page.goto("/");
    await page.getByLabel(/Choose a road photo/).setInputFiles(NOT_A_PHOTO);

    // Next.js also keeps an empty role="alert" route announcer, so match the message itself.
    await expect(page.getByRole("alert").filter({ hasText: "I can only read JPEG and PNG photos." })).toBeVisible();
    expect(apiCalls).toEqual([]);
  });
});
