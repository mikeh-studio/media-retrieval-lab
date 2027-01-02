import type { Page } from "@playwright/test";
import { expect, test } from "./fixtures";

const passage = (index: number, text: string) => ({
  id: `p${index}`,
  video_id: "video1",
  video_title: "First video",
  chunk_index: index,
  start: index * 10,
  end: index * 10 + 10,
  text,
  language: "en",
  url: `https://www.youtube.com/watch?v=video1&t=${index * 10}s`,
});
const FIRST = passage(0, "First pass passage.");
const IMPROVED = passage(1, "Improved passage.");
const JAPANESE = {
  ...passage(2, "\u65e5\u672c\u8a9e\u306e\u62b9\u7c8b\u3002"),
  language: "ja",
  video_title: "\u9577\u3044\u30bf\u30a4\u30c8\u30eb".repeat(20),
};
const ALL = [FIRST, IMPROVED, JAPANESE];

async function mockSearch(
  page: Page,
  {
    expansion = { translation_applied: true } as object,
    estimate = { estimate_id: "e1", estimated_cost: null } as object,
    secondStatus = 200,
    improved = [IMPROVED],
  } = {},
) {
  const searches: any[] = [];
  const snapshots: any[] = [];
  const estimates: any[] = [];
  let release = () => {};
  const held = new Promise<void>((resolve) => (release = resolve));
  await page.addInitScript(() => {
    sessionStorage.setItem("yt_rag_intro_seen", "1");
    sessionStorage.setItem(
      "yt_rag_search_scope",
      JSON.stringify({ mode: "videos", videoIds: ["video1"] }),
    );
  });
  await page.route("**/v1/videos", (route) =>
    route.fulfill({
      json: { videos: [{ video_id: "video1", title: "First video" }] },
    }),
  );
  await page.route("**/v1/workspace/settings", (route) =>
    route.fulfill({
      json: {
        providers: [
          {
            id: "chatgpt",
            configured: true,
            default_model: "gpt-6-luna",
            models: [{ id: "gpt-6-luna", label: "GPT-6 Luna" }],
          },
          {
            id: "codex_cli",
            configured: true,
            default_model: "codex-default",
            models: [],
          },
        ],
      },
    }),
  );
  await page.route("**/v1/search", async (route) => {
    const body = route.request().postDataJSON();
    searches.push(body);
    if (!body.video_routing) return route.fulfill({ json: { results: [FIRST] } });
    await held;
    return route.fulfill({
      status: secondStatus,
      json: {
        results: improved,
        retrieval_details: {
          video_routing: { query_expansion: expansion },
        },
      },
    });
  });
  await page.route("**/v1/evidence/**", (route) => {
    const path = new URL(route.request().url()).pathname.split("/").pop();
    const body = route.request().postDataJSON();
    if (path === "snapshots") {
      snapshots.push(body);
      // The server keeps the first passages on top.
      const indexes = [...(body.first_passages || []), ...body.passages].map(
        (p: any) => p.chunk_index,
      );
      return route.fulfill({
        json: {
          snapshot_id: `s${snapshots.length}`,
          passages: [...new Set(indexes)].map((index) => ALL[index]),
          query_language: "en",
        },
      });
    }
    if (path === "estimate") {
      estimates.push(body);
      return route.fulfill({ json: estimate });
    }
    return route.fulfill({ json: { passages: [] } });
  });
  return { searches, snapshots, estimates, release: () => release() };
}

async function find(page: Page) {
  await page.getByLabel("Query").fill("What happened?");
  await page.getByRole("button", { name: "Find passages" }).click();
}

const status = (page: Page) => page.getByTestId("search-improvement");
const transcripts = (page: Page) =>
  page.locator(".workspace-passage .workspace-transcript");
const transcript = (page: Page) => transcripts(page).first();
const BOTH = ["First pass passage.", "Improved passage."];

test("shows fast results, then adds the routed search below them", async ({
  page,
}) => {
  const mock = await mockSearch(page);
  await page.goto("/index.html#/qa");
  await find(page);

  await expect(transcript(page)).toHaveText("First pass passage.");
  await expect(status(page)).toHaveText("Looking for more passages in every language…");
  await expect(
    page.getByRole("button", { name: "Review cost and answer" }),
  ).toBeEnabled();
  mock.release();
  await expect(transcripts(page)).toHaveText(BOTH);
  await expect(status(page)).toHaveText("Added 1 passage.");
  await expect(page.getByText("2 passages selected")).toBeVisible();

  expect(mock.searches[0]).toMatchObject({ k: 5, video_ids: ["video1"] });
  expect(mock.searches[0].video_routing).toBeUndefined();
  expect(mock.searches[1]).toMatchObject({
    k: 20,
    video_routing: "multi_vector",
    provider: "chatgpt",
    video_ids: ["video1"],
  });
  await page.getByRole("button", { name: "Review cost and answer" }).click();
  await expect(page.getByText("Estimated cost unavailable.")).toBeVisible();
  expect(mock.snapshots.at(-1).passages).toEqual([
    { video_id: "video1", chunk_index: 0 },
    { video_id: "video1", chunk_index: 1 },
  ]);
});

for (const interaction of ["selection", "context", "estimate"]) {
  test(`keeps the results after the user changed the ${interaction}`, async ({
    page,
  }) => {
    const mock = await mockSearch(page);
    await page.goto("/index.html#/qa");
    await find(page);
    await expect(transcript(page)).toHaveText("First pass passage.");
    if (interaction === "selection")
      await page.getByLabel("Include in answer").uncheck();
    else if (interaction === "context")
      await page
        .getByRole("button", { name: /Read surrounding transcript/ })
        .click();
    else {
      await page
        .getByRole("button", { name: "Review cost and answer" })
        .click();
      await expect(page.getByText("Estimated cost unavailable.")).toBeVisible();
    }
    mock.release();
    const show = page.getByRole("button", { name: "Add 1 passage" });
    await expect(show).toBeVisible();
    await expect(transcripts(page)).toHaveText(["First pass passage."]);
    await show.click();
    await expect(transcripts(page)).toHaveText(BOTH);
    await expect(status(page)).toHaveText("Added 1 passage.");
    // A passage the user left out stays out.
    await expect(
      page.getByText(
        interaction === "selection" ? "1 passage selected" : "2 passages selected",
      ),
    ).toBeVisible();
    await expect(page.locator(".workspace-estimate")).toHaveCount(0);
  });
}

test("adds only the question's language when the translation fails", async ({
  page,
}) => {
  const mock = await mockSearch(page, {
    expansion: {
      translation_applied: false,
      error: "no key",
      query_language: "en",
    },
    improved: [JAPANESE, IMPROVED],
  });
  mock.release();
  await page.goto("/index.html#/qa");
  await find(page);
  await expect(transcripts(page)).toHaveText(BOTH);
  await expect(status(page)).toHaveText(
    "Couldn't translate your question, so only English passages were added.",
  );
});

test("offers same-language passages after a failed translation once the user has started", async ({
  page,
}) => {
  const mock = await mockSearch(page, {
    expansion: { error: "no key", query_language: "en" },
    improved: [JAPANESE, IMPROVED],
  });
  await page.goto("/index.html#/qa");
  await find(page);
  await page.getByLabel("Include in answer").uncheck();
  mock.release();
  await expect(status(page)).toContainText(
    "Couldn't translate your question. More passages in its language are ready.",
  );
  await page.getByRole("button", { name: "Add 1 passage" }).click();
  await expect(transcripts(page)).toHaveText(BOTH);
  await expect(page.getByText("1 passage selected")).toBeVisible();
});

test("keeps the first results when a failed translation leaves nothing new", async ({
  page,
}) => {
  const mock = await mockSearch(page, {
    expansion: { error: "no key", query_language: "en" },
    improved: [JAPANESE],
  });
  mock.release();
  await page.goto("/index.html#/qa");
  await find(page);
  await expect(status(page)).toHaveText(
    "Couldn't translate your question. Showing the first results.",
  );
  await expect(transcripts(page)).toHaveText(["First pass passage."]);
});

test("groups passages in another language, and fits a phone with long titles", async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 });
  const mock = await mockSearch(page, { improved: [IMPROVED, JAPANESE] });
  mock.release();
  await page.goto("/index.html#/qa");
  await find(page);
  await expect(transcripts(page)).toHaveCount(3);
  await expect(page.locator("aside .workspace-language")).toHaveText("In Japanese");
  const right = await page
    .locator(".workspace-find *")
    .evaluateAll((items) =>
      Math.max(
        ...items
          .filter((item) => !item.closest(".workspace-sidebar-source"))
          .map((item) => item.getBoundingClientRect().right),
      ),
    );
  expect(right).toBeLessThanOrEqual(390);
});

test("opens cited passages by their number in the list", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  const mock = await mockSearch(page, {
    estimate: { estimate_id: "e1", estimated_cost: 0 },
  });
  await page.route("**/v1/evidence/answer", (route) =>
    route.fulfill({
      json: {
        status: "answered",
        answer: "It improved. [1] It also changed. [1]",
        doubtful_markers: [1],
        citations: [
          {
            citation_id: 1,
            video_title: "First video",
            timestamp_range_label: "0:10-0:20",
            text: IMPROVED.text,
            url: IMPROVED.url,
          },
        ],
      },
    }),
  );
  mock.release();
  await page.goto("/index.html#/qa");
  await find(page);
  await expect(transcripts(page)).toHaveText(BOTH);
  // Leaving out passage 1 makes passage 2 the answer's first source.
  await page.getByLabel("Include in answer").first().uncheck();
  await page.getByRole("button", { name: "Review cost and answer" }).click();
  await page.getByRole("button", { name: "Generate answer" }).click();
  const answer = page.locator(".workspace-answer");
  await expect(answer.locator(".workspace-answer-text")).toHaveText(
    "It improved. [2] It also changed. [2] Check this source. It may not support this sentence.",
  );
  await expect(answer.locator("li")).toContainText("[2] First video 0:10-0:20");
  await answer
    .getByRole("button", { name: /^Read passage 2, First video/ })
    .first()
    .click();
  const opened = page.locator("#passage-video1-1");
  await expect(opened).toBeFocused();
  const top = (selector: string, edge: "top" | "bottom") =>
    page.locator(selector).evaluate((item, side) => item.getBoundingClientRect()[side], edge);
  // The sticky header does not cover the passage.
  expect(await top("#passage-video1-1", "top")).toBeGreaterThanOrEqual(
    await top(".appbar", "bottom"),
  );
  await expect(page.locator("aside a.active")).toContainText("Improved passage.");
  await page.getByRole("button", { name: "Back to answer" }).click();
  await expect(answer).toBeInViewport();
});

test("holds new passages once a passage is opened from the list", async ({ page }) => {
  const mock = await mockSearch(page);
  await page.goto("/index.html#/qa");
  await find(page);
  await page.locator("aside a").first().click();
  mock.release();
  await expect(page.getByRole("button", { name: "Add 1 passage" })).toBeVisible();
  await expect(transcripts(page)).toHaveText(["First pass passage."]);
});

test("cannot add passages, and so lose the answer, while it is being written", async ({
  page,
}) => {
  const mock = await mockSearch(page, {
    estimate: { estimate_id: "e1", estimated_cost: 0 },
  });
  let finish = () => {};
  const written = new Promise<void>((resolve) => (finish = resolve));
  await page.route("**/v1/evidence/answer", async (route) => {
    await written;
    await route.fulfill({
      json: { status: "answered", answer: "Kept answer. [1]", citations: [] },
    });
  });
  await page.goto("/index.html#/qa");
  await find(page);
  await page.getByRole("button", { name: "Review cost and answer" }).click();
  const generate = page.getByRole("button", { name: "Generate answer" });
  await expect(generate).toBeVisible();
  mock.release();
  const add = page.getByRole("button", { name: "Add 1 passage" });
  await expect(add).toBeEnabled();
  await generate.click();
  await expect(add).toBeDisabled();
  finish();
  await expect(page.locator(".workspace-answer-text")).toHaveText("Kept answer. [1]");
  await expect(add).toBeEnabled();
});

test("opens the numbered passage, not its copy in surrounding transcript, by keyboard", async ({
  page,
}) => {
  const mock = await mockSearch(page, {
    estimate: { estimate_id: "e1", estimated_cost: 0 },
  });
  await page.route("**/v1/evidence/context", (route) =>
    route.fulfill({ json: { passages: [FIRST, IMPROVED] } }),
  );
  await page.route("**/v1/evidence/answer", (route) =>
    route.fulfill({
      json: { status: "answered", answer: "It improved. [2]", citations: [] },
    }),
  );
  mock.release();
  await page.goto("/index.html#/qa");
  await find(page);
  await expect(transcripts(page)).toHaveText(BOTH);
  await page.getByRole("button", { name: /Read surrounding transcript/ }).first().click();
  await expect(page.locator(".workspace-context .workspace-passage")).toHaveCount(1);
  await page.getByRole("button", { name: "Review cost and answer" }).click();
  await page.getByRole("button", { name: "Generate answer" }).click();
  const citation = page.getByRole("button", { name: /^Read passage 2/ });
  await citation.press("Enter");
  const opened = page.locator("#passage-video1-1");
  await expect(opened).toHaveCount(1);
  await expect(opened).toBeFocused();
  await expect(opened.locator(".workspace-passage-head strong")).toHaveText("2");
  await expect(opened).toHaveCSS("outline-style", "solid");
  await page.getByRole("button", { name: "Back to answer" }).press("Enter");
  await expect(citation).toBeFocused();
});

test("leaves out an added passage that the reader had already removed", async ({ page }) => {
  const mock = await mockSearch(page);
  await page.route("**/v1/evidence/context", (route) =>
    route.fulfill({ json: { passages: [FIRST, IMPROVED] } }),
  );
  await page.goto("/index.html#/qa");
  await find(page);
  await page.getByRole("button", { name: /Read surrounding transcript/ }).click();
  const neighbor = page.locator(".workspace-context").getByLabel("Include in answer");
  await neighbor.check();
  await neighbor.uncheck();
  mock.release();
  await page.getByRole("button", { name: "Add 1 passage" }).click();
  await expect(page.locator("aside a")).toHaveCount(2);
  await expect(page.getByText("1 passage selected")).toBeVisible();
});

test("returns to a citation far down a long answer", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  const mock = await mockSearch(page, {
    estimate: { estimate_id: "e1", estimated_cost: 0 },
  });
  await page.route("**/v1/evidence/answer", (route) =>
    route.fulfill({
      json: {
        status: "answered",
        answer: `${"A long answer. ".repeat(200)}It improved. [2]`,
        citations: [],
      },
    }),
  );
  mock.release();
  await page.goto("/index.html#/qa");
  await find(page);
  await expect(transcripts(page)).toHaveText(BOTH);
  await page.getByRole("button", { name: "Review cost and answer" }).click();
  await page.getByRole("button", { name: "Generate answer" }).click();
  const citation = page.getByRole("button", { name: /^Read passage 2/ });
  await citation.click();
  await expect(page.locator("#passage-video1-1")).toBeFocused();
  await expect(citation).not.toBeInViewport();
  await page.getByRole("button", { name: "Back to answer" }).click();
  await expect(citation).toBeFocused();
  await expect(citation).toBeInViewport();
});

test("keeps one length for concise answers", async ({ page }) => {
  await page.goto("/index.html#/settings");
  const saved = () =>
    page.evaluate(
      () =>
        JSON.parse(localStorage.getItem("youtube-rag-workspace-preferences-v1") || "{}")
          .max_output_tokens,
    );
  const length = page.getByLabel("Response length");
  await length.selectOption("detailed");
  await page.getByRole("button", { name: /save/i }).click();
  expect(await saved()).toBe(1000);
  await length.selectOption("concise");
  await page.getByRole("button", { name: /save/i }).click();
  expect(await saved()).toBe(800);
});

test("keeps the first results quietly when the second step fails", async ({
  page,
}) => {
  const mock = await mockSearch(page, { secondStatus: 500 });
  mock.release();
  await page.goto("/index.html#/qa");
  await find(page);
  await expect(status(page)).toContainText(
    "Couldn't look for more passages.",
  );
  await expect(transcript(page)).toHaveText("First pass passage.");
  await expect(page.getByRole("alert")).toHaveCount(0);
});

test("drops a late second step, and runs only the fast step when turned off", async ({
  page,
}) => {
  const mock = await mockSearch(page);
  await page.goto("/index.html#/qa");
  await find(page);
  await expect(transcript(page)).toHaveText("First pass passage.");
  await page.getByText("Advanced").click();
  await expect(page.getByLabel("Top K")).toHaveAttribute("max", "20");
  await page.getByLabel("Search across languages").uncheck();
  const late = page.waitForResponse("**/v1/search");
  mock.release();
  await late;
  await expect(page.locator(".workspace-passage")).toHaveCount(0);
  await page.getByRole("button", { name: "Find passages" }).click();
  await expect(transcript(page)).toHaveText("First pass passage.");
  await expect(status(page)).toBeEmpty();
  expect(mock.searches).toHaveLength(3);
});

test("shows a known cost without asking for an acknowledgement", async ({
  page,
}) => {
  const mock = await mockSearch(page, {
    estimate: {
      estimate_id: "e1",
      estimated_cost: 0.004449,
      price_basis: "Upper bound at list price.",
    },
  });
  mock.release();
  await page.goto("/index.html#/qa");
  await find(page);
  await expect(transcripts(page)).toHaveText(BOTH);
  await page.getByRole("button", { name: "Review cost and answer" }).click();
  await expect(page.getByText("Estimated cost: up to $0.0045")).toBeVisible();
  await expect(page.getByText("Upper bound at list price.")).toBeVisible();
  await expect(page.getByLabel(/I understand/)).toHaveCount(0);
  await expect(
    page.getByRole("button", { name: "Generate answer" }),
  ).toBeEnabled();
});

test("streams the answer, then replaces it with the result", async ({
  page,
}) => {
  await page.addInitScript(() => {
    const real = window.fetch.bind(window);
    // browser-session.js calls this with a finished Request.
    window.fetch = async (input: any, init?: any) => {
      if (!String(input?.url || input).includes("/v1/evidence/answer"))
        return real(input, init);
      (window as any).__answerBody = await input.clone().json();
      const stream = new ReadableStream({
        start(controller) {
          const encoder = new TextEncoder();
          (window as any).__push = (text: string) =>
            controller.enqueue(encoder.encode(text));
          (window as any).__close = () => controller.close();
        },
      });
      return new Response(stream, {
        headers: { "content-type": "application/x-ndjson" },
      });
    };
  });
  const mock = await mockSearch(page, {
    estimate: {
      estimate_id: "e1",
      estimated_cost: 0,
      price_basis: "Included in your Codex CLI subscription.",
    },
  });
  mock.release();
  await page.goto("/index.html#/qa");
  await find(page);
  await expect(transcripts(page)).toHaveText(BOTH);
  await page.getByRole("button", { name: "Review cost and answer" }).click();
  await expect(
    page.getByText("Included in your Codex CLI subscription."),
  ).toBeVisible();
  const push = async (text: string) => {
    await page.waitForFunction(() => (window as any).__push);
    await page.evaluate((value) => (window as any).__push(value), text);
  };
  const close = () =>
    page.evaluate(() => {
      (window as any).__close();
      (window as any).__push = undefined;
    });
  const generate = page.getByRole("button", { name: "Generate answer" });
  const live = page.getByTestId("answer-stream");
  await expect(live).toHaveAttribute("aria-live", "polite");

  await generate.click();
  await push('{"type":"delta","text":"Half a "}\n{"type":"del');
  await expect(live).toHaveText("Half a");
  await push('ta","text":"sentence"}\n');
  await expect(live).toHaveText("Half a sentence");
  await close();
  await expect(page.getByRole("alert")).toHaveText(
    "The reply ended before a result arrived. Try again.",
  );
  await expect(live).toBeEmpty();

  await generate.click();
  await push('{"type":"delta","text":"Draft"}\n');
  await expect(live).toHaveText("Draft");
  await push(
    '{"type":"result","ok":true,"status":"answered","answer":"Final answer."}',
  );
  await close();
  await expect(page.locator(".workspace-answer")).toContainText(
    "Final answer.",
  );
  await expect(page.getByTestId("answer-status")).toContainText(
    "Answered from evidence",
  );
  await expect(live).toBeEmpty();
  expect(await page.evaluate(() => (window as any).__answerBody)).toMatchObject(
    { stream: true, cost_acknowledged: false, estimate_id: "e1" },
  );
});

test("falls back to the configured default for a model no longer offered", async ({
  page,
}) => {
  await page.addInitScript(() => {
    localStorage.setItem(
      "youtube-rag-workspace-preferences-v1",
      JSON.stringify({ provider: "chatgpt", model: "gpt-5.4-mini" }),
    );
  });
  const mock = await mockSearch(page);
  mock.release();
  await page.goto("/index.html#/qa");
  await find(page);
  await expect(transcripts(page)).toHaveText(BOTH);
  expect(mock.searches[1].model).toBeUndefined();
  await page.getByRole("button", { name: "Review cost and answer" }).click();
  await expect(page.getByText("chatgpt configured default")).toBeVisible();
  expect(mock.estimates[0].model).toBeUndefined();

  await page.goto("/index.html#/settings");
  const model = page.getByLabel("Model");
  await expect(model).toHaveValue("");
  await expect(model.locator("option")).toHaveText([
    "Use configured default",
    "GPT-6 Luna",
  ]);
  await expect(page.getByLabel("Default provider").locator("option")).toHaveText(
    ["OpenAI", "Codex CLI"],
  );
  await page.getByRole("button", { name: "Save defaults" }).click();
  expect(
    await page.evaluate(
      () =>
        JSON.parse(
          localStorage.getItem("youtube-rag-workspace-preferences-v1")!,
        ).model,
    ),
  ).toBe("");
});

test("fits a phone while results are being improved", async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 812 });
  const mock = await mockSearch(page);
  await page.goto("/index.html#/qa");
  await find(page);
  await page.getByLabel("Include in answer").uncheck();
  await page.getByText("Advanced").click();
  await page.getByLabel("Include in answer").check();
  mock.release();
  await expect(
    page.getByRole("button", { name: "Add 1 passage" }),
  ).toBeVisible();
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth),
  ).toBeLessThanOrEqual(375);
});
