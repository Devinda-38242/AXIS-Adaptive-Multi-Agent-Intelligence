import type { JSX, ReactNode } from "react";

type MarkdownBlock =
  | { type: "paragraph"; text: string }
  | { type: "quote"; text: string }
  | { type: "heading"; text: string; level: number }
  | { type: "unordered"; items: string[] }
  | { type: "ordered"; items: string[] }
  | { type: "code"; text: string; language?: string }
  | { type: "rule" };

function isBlockStart(line: string): boolean {
  return /^(#{1,6}\s|\s*[-*+]\s+|\s*\d+[.)]\s+|\s*>|\s*```|\s*(?:---+|\*\*\*+)$)/.test(line);
}

function parseBlocks(markdown: string): MarkdownBlock[] {
  const lines = markdown.replace(/\r\n?/g, "\n").split("\n");
  const blocks: MarkdownBlock[] = [];
  for (let index = 0; index < lines.length;) {
    const line = lines[index];
    if (!line.trim()) { index += 1; continue; }
    const fence = line.match(/^\s*```\s*([\w-]*)\s*$/);
    if (fence) {
      index += 1;
      const code: string[] = [];
      while (index < lines.length && !/^\s*```/.test(lines[index])) code.push(lines[index++]);
      if (index < lines.length) index += 1;
      blocks.push({ type: "code", text: code.join("\n"), language: fence[1] });
      continue;
    }
    const heading = line.match(/^(#{1,6})\s+(.+)$/);
    if (heading) { blocks.push({ type: "heading", level: heading[1].length, text: heading[2] }); index += 1; continue; }
    if (/^\s*(?:---+|\*\*\*+)$/.test(line)) { blocks.push({ type: "rule" }); index += 1; continue; }
    const quote = line.match(/^\s*>\s?(.*)$/);
    if (quote) { blocks.push({ type: "quote", text: quote[1] }); index += 1; continue; }
    const unordered = line.match(/^\s*[-*+]\s+(.+)$/);
    const ordered = line.match(/^\s*\d+[.)]\s+(.+)$/);
    if (unordered || ordered) {
      const type = unordered ? "unordered" : "ordered";
      const items: string[] = [];
      while (index < lines.length) {
        const item = type === "unordered"
          ? lines[index].match(/^\s*[-*+]\s+(.+)$/)
          : lines[index].match(/^\s*\d+[.)]\s+(.+)$/);
        if (!item) break;
        items.push(item[1]);
        index += 1;
      }
      blocks.push({ type, items });
      continue;
    }
    const paragraph = [line.trim()];
    index += 1;
    while (index < lines.length && lines[index].trim() && !isBlockStart(lines[index])) {
      paragraph.push(lines[index].trim());
      index += 1;
    }
    blocks.push({ type: "paragraph", text: paragraph.join(" ") });
  }
  return blocks;
}

function isSafeWebLink(href: string): boolean {
  try {
    return ["http:", "https:"].includes(new URL(href).protocol);
  } catch {
    return false;
  }
}

function renderInline(text: string, keyPrefix: string): ReactNode[] {
  const pattern = /(\[([^\]]+)\]\(([^)\s]+)\)|\*\*(.+?)\*\*|`([^`]+)`|(?<!\*)\*(?!\s)(.+?)(?<!\s)\*)/g;
  const nodes: ReactNode[] = [];
  let cursor = 0;
  let match: RegExpExecArray | null;
  let key = 0;
  while ((match = pattern.exec(text))) {
    if (match.index > cursor) nodes.push(text.slice(cursor, match.index));
    const value = match[0];
    if (match[2] && match[3]) {
      nodes.push(isSafeWebLink(match[3])
        ? <a key={`${keyPrefix}-${key++}`} href={match[3]} target="_blank" rel="noreferrer">{match[2]}</a>
        : value);
    } else if (match[4]) nodes.push(<strong key={`${keyPrefix}-${key++}`}>{match[4]}</strong>);
    else if (match[5]) nodes.push(<code key={`${keyPrefix}-${key++}`}>{match[5]}</code>);
    else if (match[6]) nodes.push(<em key={`${keyPrefix}-${key++}`}>{match[6]}</em>);
    cursor = match.index + value.length;
  }
  if (cursor < text.length) nodes.push(text.slice(cursor));
  return nodes;
}

export default function MarkdownMessage({ content }: { content: string }) {
  const blocks = parseBlocks(content);
  return <div className="axis-chat__markdown">{blocks.map((block, index) => {
    const key = `block-${index}`;
    if (block.type === "rule") return <hr key={key}/>;
    if (block.type === "code") return <pre key={key}><code className={block.language ? `language-${block.language}` : undefined}>{block.text}</code></pre>;
    if (block.type === "unordered" || block.type === "ordered") {
      const List = block.type === "unordered" ? "ul" : "ol";
      return <List key={key}>{block.items.map((item, itemIndex) => <li key={`${key}-${itemIndex}`}>{renderInline(item, `${key}-${itemIndex}`)}</li>)}</List>;
    }
    if (block.type === "heading") {
      const Heading = `h${block.level}` as keyof JSX.IntrinsicElements;
      return <Heading key={key}>{renderInline(block.text, key)}</Heading>;
    }
    if (block.type === "quote") return <blockquote key={key}>{renderInline(block.text, key)}</blockquote>;
    return <p key={key}>{renderInline(block.text, key)}</p>;
  })}</div>;
}
