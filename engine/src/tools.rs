pub fn positional(name: &str, i: usize) -> Option<&'static str> {
    let order: &[&str] = match name {
        "read" => &["path", "offset", "limit"],
        "write" => &["path", "content"],
        "edit" => &["path", "old", "new", "all"],
        "find" => &["name", "text", "path"],
        "shell" => &["command", "dir", "background", "task"],
        "browser" => &["action", "query", "url", "ref", "text", "path", "index"],
        "ask" => &["question"],
        "video" => &["action", "path"],
        _ => &[],
    };
    order.get(i).copied()
}

pub const STYLE: &str = "When you write code in a reply, or a whole file such as a web page, put it in a fenced code block with its language after the opening fence, for example ```html. Write everything else as normal text, with headings, lists or tables where they help.";

pub const DIRECT: &str = "Thinking is off. Begin with the answer itself. Never write down your reasoning, plans, notes to yourself or remarks about what the user is asking.";

pub const PLAIN: &str = "Tools are turned off in this chat, so you cannot create or save files, run commands or browse the web. If the user asks for that, give them the full result here and mention they can turn tools on with the wrench button under the message box so you can do it for them.";
