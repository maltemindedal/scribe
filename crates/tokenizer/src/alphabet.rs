//! GPT-2's byte alphabet, in which the file has the text of a normal token.
//!
//! A printable byte of Latin-1 is its own character. The other 68, in order,
//! are U+0100 to U+0143, so a space is `Ġ` (`unicode_byte_to_utf8` in
//! llama.cpp's `src/unicode.cpp`).

pub(crate) fn character(byte: u8) -> char {
    let shift = match byte {
        0..=0x20 => 0x100,
        0x7f..=0xa0 => 0x121 - 0x7f,
        0xad => 0x143 - 0xad,
        _ => 0,
    };
    // Below U+0144, so there is always a character.
    char::from_u32(u32::from(byte) + shift).unwrap_or_default()
}

/// The byte that a character stands for, or `None` outside the alphabet.
pub(crate) fn byte(character: char) -> Option<u8> {
    let code = u32::from(character);
    let byte = match code {
        0x21..=0x7e | 0xa1..=0xac | 0xae..=0xff => code,
        0x100..=0x120 => code - 0x100,
        0x121..=0x142 => code - (0x121 - 0x7f),
        0x143 => 0xad,
        _ => return None,
    };
    u8::try_from(byte).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn printable_bytes_are_themselves_and_the_others_follow_in_order() {
        let mut others = '\u{100}'..;
        for b in 0..=u8::MAX {
            let c = character(b);
            match b {
                b'!'..=b'~' | 0xa1..=0xac | 0xae..=0xff => assert_eq!(c, char::from(b)),
                _ => assert_eq!(Some(c), others.next(), "{b:#x}"),
            }
            assert_eq!(byte(c), Some(b));
        }
        assert_eq!(others.next(), Some('\u{144}'));
        assert_eq!((character(b' '), character(b'\n')), ('Ġ', 'Ċ'));
    }

    #[test]
    fn exactly_256_characters_are_in_the_alphabet() {
        let known = ('\0'..=char::MAX).filter(|&c| byte(c).is_some());
        assert_eq!(known.count(), 256);
    }
}
