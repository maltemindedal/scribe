//! A strict JSON reader for the output of `cargo metadata`. The workspace
//! allows no JSON crate here. Input it does not understand is an error, so a
//! change in Cargo's output cannot look like a graph without edges.

use std::collections::BTreeMap;

#[derive(Debug, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    /// The digits as written. The graph needs no arithmetic.
    Number(String),
    Text(String),
    List(Vec<Json>),
    Object(BTreeMap<String, Json>),
}

/// Cargo nests about ten levels.
const MAX_DEPTH: usize = 64;

pub fn parse(text: &str) -> Result<Json, String> {
    let mut reader = Reader { text, at: 0 };
    let value = reader.value(0)?;
    reader.space();
    if reader.at < text.len() {
        return Err(reader.error("text after the value"));
    }
    Ok(value)
}

struct Reader<'a> {
    text: &'a str,
    /// A byte offset, always between two characters.
    at: usize,
}

impl Reader<'_> {
    fn error(&self, what: &str) -> String {
        format!("JSON byte {}: {what}", self.at)
    }

    fn peek(&self) -> Option<char> {
        self.text[self.at..].chars().next()
    }

    fn space(&mut self) {
        while let Some(' ' | '\n' | '\r' | '\t') = self.peek() {
            self.at += 1;
        }
    }

    fn eat(&mut self, token: &str) -> bool {
        let found = self.text[self.at..].starts_with(token);
        if found {
            self.at += token.len();
        }
        found
    }

    fn value(&mut self, depth: usize) -> Result<Json, String> {
        if depth > MAX_DEPTH {
            return Err(self.error("too many levels"));
        }
        self.space();
        match self.peek() {
            Some('{') => self.object(depth),
            Some('[') => self.list(depth),
            Some('"') => self.string().map(Json::Text),
            Some('-' | '0'..='9') => self.number(),
            _ if self.eat("null") => Ok(Json::Null),
            _ if self.eat("true") => Ok(Json::Bool(true)),
            _ if self.eat("false") => Ok(Json::Bool(false)),
            _ => Err(self.error("expected a value")),
        }
    }

    fn list(&mut self, depth: usize) -> Result<Json, String> {
        self.at += 1;
        let mut items = Vec::new();
        self.space();
        if self.eat("]") {
            return Ok(Json::List(items));
        }
        loop {
            items.push(self.value(depth + 1)?);
            self.space();
            if self.eat("]") {
                return Ok(Json::List(items));
            }
            if !self.eat(",") {
                return Err(self.error("expected `,` or `]`"));
            }
        }
    }

    fn object(&mut self, depth: usize) -> Result<Json, String> {
        self.at += 1;
        let mut fields = BTreeMap::new();
        self.space();
        if self.eat("}") {
            return Ok(Json::Object(fields));
        }
        loop {
            self.space();
            let key = self.string()?;
            self.space();
            if !self.eat(":") {
                return Err(self.error("expected `:`"));
            }
            let value = self.value(depth + 1)?;
            if fields.contains_key(&key) {
                return Err(self.error(&format!("the key `{key}` is repeated")));
            }
            fields.insert(key, value);
            self.space();
            if self.eat("}") {
                return Ok(Json::Object(fields));
            }
            if !self.eat(",") {
                return Err(self.error("expected `,` or `}`"));
            }
        }
    }

    fn string(&mut self) -> Result<String, String> {
        if !self.eat("\"") {
            return Err(self.error("expected a string"));
        }
        let mut out = String::new();
        loop {
            let c = self
                .peek()
                .ok_or_else(|| self.error("the string does not end"))?;
            if c.is_ascii_control() && c != '\u{7f}' {
                return Err(self.error("a control character in a string"));
            }
            self.at += c.len_utf8();
            match c {
                '"' => return Ok(out),
                '\\' => out.push(self.escape()?),
                c => out.push(c),
            }
        }
    }

    fn escape(&mut self) -> Result<char, String> {
        for (letter, c) in [
            ("\"", '"'),
            ("\\", '\\'),
            ("/", '/'),
            ("b", '\u{8}'),
            ("f", '\u{c}'),
            ("n", '\n'),
            ("r", '\r'),
            ("t", '\t'),
        ] {
            if self.eat(letter) {
                return Ok(c);
            }
        }
        // `from_u32` also refuses a surrogate.
        let c = self.text[self.at..]
            .strip_prefix('u')
            .and_then(|rest| rest.get(..4))
            .filter(|hex| hex.bytes().all(|b| b.is_ascii_hexdigit()))
            .and_then(|hex| u32::from_str_radix(hex, 16).ok())
            .and_then(char::from_u32)
            .ok_or_else(|| self.error("an unknown escape"))?;
        self.at += 5;
        Ok(c)
    }

    fn digits(&mut self) -> Result<(), String> {
        let start = self.at;
        while let Some('0'..='9') = self.peek() {
            self.at += 1;
        }
        if self.at == start {
            return Err(self.error("expected a digit"));
        }
        Ok(())
    }

    fn number(&mut self) -> Result<Json, String> {
        let start = self.at;
        self.eat("-");
        // A number has no leading zero, so whatever follows one is not read.
        if !self.eat("0") {
            self.digits()?;
        }
        if self.eat(".") {
            self.digits()?;
        }
        if self.eat("e") || self.eat("E") {
            let _ = self.eat("+") || self.eat("-");
            self.digits()?;
        }
        Ok(Json::Number(self.text[start..self.at].to_owned()))
    }
}

#[test]
fn every_kind_of_value_is_read() {
    let text =
        r#" {"a": [null, true, false, -1.5e+3, 0], "b\"\\\/\n\u00e9": "é", "c": {}, "d": []} "#;
    let list = vec![
        Json::Null,
        Json::Bool(true),
        Json::Bool(false),
        Json::Number("-1.5e+3".into()),
        Json::Number("0".into()),
    ];
    let want = BTreeMap::from([
        ("a".to_owned(), Json::List(list)),
        ("b\"\\/\né".to_owned(), Json::Text("é".into())),
        ("c".to_owned(), Json::Object(BTreeMap::new())),
        ("d".to_owned(), Json::List(Vec::new())),
    ]);
    assert_eq!(parse(text), Ok(Json::Object(want)));
}

#[test]
fn anything_else_is_an_error() {
    let deep = "[".repeat(1000);
    for (text, why) in [
        ("", "expected a value"),
        ("{} {}", "text after the value"),
        ("{\"a\": 1, \"a\": 2}", "the key `a` is repeated"),
        ("[1, 2", "expected `,` or `]`"),
        ("[1, ]", "expected a value"),
        ("[1 2]", "expected `,` or `]`"),
        ("{\"a\": 1, }", "expected a string"),
        ("{\"a\" 1}", "expected `:`"),
        ("{a: 1}", "expected a string"),
        ("{\"a\": 1", "expected `,` or `}`"),
        ("nul", "expected a value"),
        ("nulls", "text after the value"),
        ("NaN", "expected a value"),
        ("01", "text after the value"),
        ("1.", "expected a digit"),
        ("-", "expected a digit"),
        ("1e", "expected a digit"),
        ("\"a", "the string does not end"),
        ("\"a\nb\"", "a control character in a string"),
        ("\"\\x\"", "an unknown escape"),
        ("\"\\u12\"", "an unknown escape"),
        ("\"\\u+123\"", "an unknown escape"),
        // One half of a surrogate pair. Cargo writes such text unescaped.
        ("\"\\ud83d\\ude00\"", "an unknown escape"),
        (&deep, "too many levels"),
    ] {
        let error = parse(text).expect_err(text);
        assert!(error.contains(why), "{text:?}: {error}");
    }
}
