import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import MarkdownMessage from "./MarkdownMessage";

describe("MarkdownMessage", () => {
  it("renders useful assistant markdown and safe web citations", () => {
    const markup = renderToStaticMarkup(
      <MarkdownMessage content={"## Findings\nA **clear** result with `code`.\n\n- First point\n- Second point\n\n[Source](https://example.org/source)"}/> ,
    );
    expect(markup).toContain("<h2>Findings</h2>");
    expect(markup).toContain("<strong>clear</strong>");
    expect(markup).toContain("<code>code</code>");
    expect(markup).toContain("<ul>");
    expect(markup).toContain('href="https://example.org/source"');
    expect(markup).toContain('rel="noreferrer"');
  });

  it("renders raw HTML as text and does not create unsafe links", () => {
    const markup = renderToStaticMarkup(
      <MarkdownMessage content={'<img src=x onerror="alert(1)"> [unsafe](javascript:alert(1))'}/> ,
    );
    expect(markup).toContain("&lt;img");
    expect(markup).not.toContain("<img");
    expect(markup).not.toContain('href="javascript:');
  });
});
