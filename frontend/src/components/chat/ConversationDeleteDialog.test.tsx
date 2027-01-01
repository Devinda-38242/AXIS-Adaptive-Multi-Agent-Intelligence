import { createElement } from "react";
import type { ReactElement, ReactNode } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import ConversationDeleteDialog from "./ConversationDeleteDialog";

function renderDialog(overrides: Partial<Parameters<typeof ConversationDeleteDialog>[0]> = {}) {
  const props = {
    title: "Quarterly retail review",
    isPending: false,
    error: null,
    canSubmit: true,
    onCancel: vi.fn(),
    onConfirm: vi.fn(),
    ...overrides,
  };
  const element = createElement(ConversationDeleteDialog, props);
  return { markup: renderToStaticMarkup(element), props, tree: ConversationDeleteDialog(props) };
}

function actionButtons(tree: ReactElement<{ children: ReactNode }>) {
  const dialog = tree.props.children as ReactElement<{ children: ReactNode }>;
  const children = dialog.props.children as ReactNode[];
  const actionGroup = children.at(-1) as ReactElement<{ children: ReactNode }>;
  return actionGroup.props.children as ReactElement<{ onClick: () => void }>[];
}

describe("conversation delete confirmation", () => {
  it("names the selected conversation in an accessible confirmation dialog", () => {
    const { markup } = renderDialog();
    expect(markup).toContain('role="alertdialog"');
    expect(markup).toContain('aria-modal="true"');
    expect(markup).toContain("Quarterly retail review");
    expect(markup).toContain("Cancel");
    expect(markup).toContain("Delete conversation");
  });

  it("wires cancellation and confirmation actions", () => {
    const { props, tree } = renderDialog();
    const buttons = actionButtons(tree);
    buttons[0].props.onClick();
    buttons[1].props.onClick();
    expect(props.onCancel).toHaveBeenCalledOnce();
    expect(props.onConfirm).toHaveBeenCalledOnce();
  });

  it("shows normalized failures and disables actions while deleting", () => {
    const { markup } = renderDialog({
      isPending: true,
      error: "The AXIS service is temporarily unavailable. Try again later.",
    });
    expect(markup).toContain('role="alert"');
    expect(markup).toContain("temporarily unavailable");
    expect(markup).toContain("Deleting");
    expect(markup.match(/disabled=""/g)).toHaveLength(2);
  });
});
