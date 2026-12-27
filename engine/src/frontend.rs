//! Russian text front end: own clean-room G2P, stress and reduction rules,
//! per-voice symbol translation, punctuation pauses and basic number spelling.

use crate::dict::Dictionary;
use crate::voice::VoiceKind;

#[derive(Clone, Debug)]
pub struct Utterance {
    pub syms: Vec<u8>,
    pub stress: Vec<bool>,
    pub pause_after: Vec<u32>, // milliseconds after phone
    /// Relative target pitch offset in semitones from the phrase declination
    /// / question-rise contour.  Used by unit selection and optionally by the
    /// renderer.
    pub f0_st: Vec<f32>,
    /// Duration multiplier for phrase-final lengthening (1.0 = none).
    pub lengthen: Vec<f32>,
    /// True for the first phone of each whitespace/punctuation-delimited word.
    /// Selection uses it to emit `#` word-boundary contexts matching the pack's
    /// unit labels (word-final and word-initial allophones).
    pub word_start: Vec<bool>,
    /// True when the final phrase is a question.
    pub question: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DebugPhone {
    pub sym: char,
    pub stress: bool,
    pub pause_ms: u32,
}

fn is_vowel_letter(c: char) -> bool {
    matches!(c, 'а' | 'о' | 'у' | 'ы' | 'э' | 'е' | 'ё' | 'и' | 'ю' | 'я')
}
fn is_iotated(c: char) -> bool {
    matches!(c, 'е' | 'ё' | 'ю' | 'я')
}
fn is_always_hard(c: char) -> bool {
    matches!(c, 'ж' | 'ш' | 'ц')
}
fn is_always_soft(c: char) -> bool {
    matches!(c, 'ч' | 'щ' | 'й')
}
fn is_soft_vowel_after_consonant(c: char) -> bool {
    matches!(c, 'е' | 'ё' | 'и' | 'ю' | 'я')
}

// (word, stressed vowel ordinal among vowel letters)
const LEXICON: &[(&str, usize)] = &[
    // test phrase and voice names
    ("привет", 1),
    ("это", 0),
    ("проверка", 1),
    ("русского", 0),
    ("голоса", 0),
    ("голос", 0),
    ("русский", 0),
    ("яр", 0),
    ("кира", 0),
    ("мила", 0),
    ("один", 1),
    ("два", 0),
    ("три", 0),
    ("линия", 0),
    ("армия", 0),
    ("знания", 0),
    ("свидания", 1),
    ("россия", 1),
    ("статья", 1),
    ("семья", 1),
    ("судья", 1),
    ("ружьё", 1),
    ("бельё", 1),
    ("питьё", 1),
    ("копьё", 1),
    ("осень", 0),
    ("дерево", 0),
    ("зелёный", 1),
    ("счастье", 0),
    ("здравствуйте", 0),
    ("восемь", 0),
    ("девять", 0),
    ("десять", 0),
    ("четыре", 1),
    ("пять", 0),
    ("шесть", 0),
    ("семь", 0),
    ("учебник", 1),
    ("музыка", 0),
    ("муравей", 2),
    ("кукушка", 1),
    ("телефон", 2),
    ("человек", 2),
    ("молоко", 2),
    ("хорошо", 2),
    ("мила", 0),
    ("зима", 1),
    ("жена", 1),
    ("филин", 0),
    ("юла", 1),
    ("еда", 1),
    ("отдых", 0),
    ("улица", 0),
    ("до", 0),
    // numerals
    ("ноль", 0),
    ("четыре", 1),
    ("пять", 0),
    ("шесть", 0),
    ("семь", 0),
    ("восемь", 0),
    ("девять", 0),
    ("десять", 0),
    ("одиннадцать", 1),
    ("двенадцать", 1),
    ("тринадцать", 1),
    ("четырнадцать", 1),
    ("пятнадцать", 1),
    ("шестнадцать", 1),
    ("семнадцать", 1),
    ("восемнадцать", 1),
    ("девятнадцать", 1),
    ("двадцать", 0),
    ("тридцать", 0),
    ("сорок", 0),
    ("пятьдесят", 2),
    ("шестьдесят", 2),
    ("семьдесят", 0),
    ("восемьдесят", 0),
    ("девяносто", 2),
    ("сто", 0),
    ("двести", 0),
    ("триста", 0),
    ("четыреста", 1),
    ("пятьсот", 1),
    ("шестьсот", 1),
    ("семьсот", 1),
    ("восемьсот", 2),
    ("девятьсот", 2),
    ("тысяча", 0),
    ("тысячи", 0),
    ("тысяч", 0),
    ("миллион", 1),
    // very common words
    ("и", 0),
    ("а", 0),
    ("о", 0),
    ("у", 0),
    ("в", 0),
    ("во", 0),
    ("на", 0),
    ("не", 0),
    ("ни", 0),
    ("с", 0),
    ("со", 0),
    ("к", 0),
    ("ко", 0),
    ("по", 0),
    ("из", 0),
    ("за", 0),
    ("до", 0),
    ("от", 0),
    ("об", 0),
    ("для", 0),
    ("да", 0),
    ("нет", 0),
    ("как", 0),
    ("так", 0),
    ("то", 0),
    ("тот", 0),
    ("эта", 0),
    ("этот", 0),
    ("эти", 0),
    ("он", 0),
    ("она", 1),
    ("они", 1),
    ("оно", 1),
    ("мы", 0),
    ("вы", 0),
    ("ты", 0),
    ("я", 0),
    ("его", 1),
    ("её", 1),
    ("чего", 1),
    ("сегодня", 1),
    ("что", 0),
    ("чтобы", 0),
    ("конечно", 1),
    ("скучно", 0),
    ("счастье", 0),
    ("счёт", 0),
    ("дождь", 0),
    ("вокзал", 1),
    ("сделать", 1),
    ("легко", 1),
    ("мягко", 0),
    ("здравствуйте", 0),
    ("пожалуйста", 1),
    ("человек", 2),
    ("телефон", 2),
    ("муравей", 2),
    ("кукушка", 1),
    ("дерево", 0),
    ("зелёный", 1),
    ("мама", 0),
    ("папа", 0),
    ("хорошо", 2),
    ("молоко", 2),
    ("москва", 1),
    ("россия", 1),
    ("одиннадцать", 1),
    ("спасибо", 1),
    ("пожалуй", 1),
    ("мир", 0),
    ("текст", 0),
    ("голос", 0),
    ("речь", 0),
    ("слово", 0),
    ("сказать", 1),
    ("читать", 1),
    ("говорить", 2),
    ("слушать", 0),
    ("работать", 1),
    ("время", 0),
    ("день", 0),
    ("год", 0),
    ("два", 0),
    ("новый", 0),
    ("большой", 1),
    ("маленький", 0),
    ("русский", 0),
    ("русская", 0),
    ("проверка", 1),
    ("тест", 0),
    ("голосовой", 2),
    ("движок", 1),
    ("синтез", 1),
    ("звук", 0),
    // days and months
    ("понедельник", 2),
    ("вторник", 0),
    ("среда", 1),
    ("четверг", 1),
    ("пятница", 0),
    ("суббота", 1),
    ("воскресенье", 2),
    ("январь", 1),
    ("февраль", 1),
    ("март", 0),
    ("апрель", 1),
    ("май", 0),
    ("июнь", 1),
    ("июль", 1),
    ("август", 0),
    ("сентябрь", 1),
    ("октябрь", 1),
    ("ноябрь", 1),
    ("декабрь", 1),
    ("месяц", 0),
    ("неделя", 1),
    ("минута", 1),
    ("секунда", 1),
    ("час", 0),
    ("утро", 0),
    ("вечер", 0),
    ("ночь", 0),
    ("завтра", 0),
    ("вчера", 0),
    // ordinal numerals
    ("первый", 0),
    ("второй", 1),
    ("третий", 0),
    ("четвёртый", 1),
    ("пятый", 0),
    ("шестой", 1),
    ("седьмой", 1),
    ("восьмой", 1),
    ("девятый", 0),
    ("десятый", 0),
    ("одиннадцатый", 1),
    ("двенадцатый", 1),
    ("тринадцатый", 1),
    ("четырнадцатый", 1),
    ("пятнадцатый", 1),
    ("шестнадцатый", 1),
    ("семнадцатый", 1),
    ("восемнадцатый", 1),
    ("девятнадцатый", 1),
    ("двадцатый", 1),
    ("тридцатый", 1),
    ("миллиард", 2),
    // common vocabulary
    ("сейчас", 1),
    ("потом", 1),
    ("здесь", 0),
    ("там", 0),
    ("тут", 0),
    ("где", 0),
    ("когда", 1),
    ("почему", 2),
    ("какой", 1),
    ("какая", 1),
    ("какое", 1),
    ("какие", 1),
    ("кто", 0),
    ("можно", 0),
    ("нужно", 0),
    ("надо", 0),
    ("хочу", 1),
    ("знаю", 0),
    ("думаю", 0),
    ("вижу", 0),
    ("слышу", 0),
    ("люблю", 1),
    ("живу", 1),
    ("работа", 1),
    ("работаю", 1),
    ("учиться", 1),
    ("учусь", 1),
    ("город", 0),
    ("страна", 1),
    ("дом", 0),
    ("квартира", 1),
    ("дорога", 1),
    ("машина", 1),
    ("поезд", 0),
    ("самолёт", 2),
    ("семья", 1),
    ("брат", 0),
    ("сестра", 1),
    ("сын", 0),
    ("дочь", 0),
    ("бабушка", 0),
    ("дедушка", 0),
    ("друг", 0),
    ("подруга", 1),
    ("ребёнок", 1),
    ("дети", 0),
    ("люди", 0),
    ("имя", 0),
    ("фамилия", 1),
    ("цвет", 0),
    ("красный", 0),
    ("синий", 0),
    ("жёлтый", 0),
    ("белый", 0),
    ("чёрный", 0),
    ("серый", 0),
    ("голубой", 2),
    ("розовый", 0),
    ("оранжевый", 1),
    ("хороший", 1),
    ("плохой", 1),
    ("красивый", 1),
    ("быстрый", 0),
    ("медленный", 0),
    ("громкий", 0),
    ("тихий", 0),
    ("высокий", 1),
    ("низкий", 0),
    ("длинный", 0),
    ("короткий", 1),
    ("север", 0),
    ("юг", 0),
    ("запад", 0),
    ("восток", 1),
    ("море", 0),
    ("река", 1),
    ("озеро", 0),
    ("лес", 0),
    ("гора", 1),
    ("поле", 0),
    ("небо", 0),
    ("солнце", 0),
    ("луна", 1),
    ("звезда", 1),
    ("снег", 0),
    ("ветер", 0),
    ("погода", 1),
    ("язык", 1),
    ("буква", 0),
    ("песня", 0),
    ("книга", 0),
    ("школа", 0),
    ("урок", 1),
    ("задача", 1),
    ("вопрос", 1),
    ("ответ", 1),
    ("пример", 1),
    ("число", 1),
    ("цифра", 0),
    ("компьютер", 1),
    ("интернет", 2),
    ("программа", 1),
    ("система", 1),
    ("файл", 0),
    ("кнопка", 0),
    ("экран", 1),
    ("клавиша", 0),
    ("мышь", 0),
    ("сеть", 0),
    ("связь", 0),
    ("служба", 0),
    ("сервис", 0),
    ("извините", 2),
    ("простите", 1),
    ("пока", 0),
    ("добрый", 0),
    ("доброе", 0),
    ("доброго", 0),
    ("вода", 1),
    ("чай", 0),
    ("кофе", 0),
    ("хлеб", 0),
    ("мясо", 0),
    ("рыба", 0),
    ("яблоко", 0),
    ("стол", 0),
    ("стул", 0),
    ("окно", 1),
    ("дверь", 0),
    ("комната", 0),
    ("кухня", 0),
];

fn stress_index_for(
    lower: &str,
    dict: &Dictionary,
    prev: Option<&str>,
    next: Option<&str>,
) -> usize {
    if let Some(v) = dict.stress_for_normalized(lower, prev, next) {
        return v;
    }
    // ё is always stressed
    let mut vi = 0usize;
    for ch in lower.chars() {
        if is_vowel_letter(ch) {
            if ch == 'ё' {
                return vi;
            }
            vi += 1;
        }
    }
    for &(w, st) in LEXICON {
        if w == lower {
            return st;
        }
    }
    let nv = lower.chars().filter(|&c| is_vowel_letter(c)).count();
    if nv <= 1 {
        return 0;
    }
    // Productive Russian suffix patterns.
    if lower.ends_with("ция") && nv >= 3 {
        return nv - 3;
    }
    if (lower.ends_with("ение") || lower.ends_with("ание") || lower.ends_with("ятие")) && nv >= 3
    {
        return nv - 3;
    }
    if (lower.ends_with("ический")
        || lower.ends_with("ическая")
        || lower.ends_with("ическое")
        || lower.ends_with("ические"))
        && nv >= 3
    {
        return nv - 3;
    }
    // Heuristic fallback: vowel-final words tend to have penultimate stress;
    // closed words often stress the last vowel.
    let last = lower.chars().last().unwrap_or(' ');
    if is_vowel_letter(last) || last == 'ь' || last == 'й' {
        nv - 2
    } else {
        nv - 1
    }
}

fn parse_phones_override(raw: &str) -> Vec<(char, bool)> {
    let mut out = Vec::with_capacity(raw.chars().count());
    let mut force_stress = false;
    for c in raw.chars() {
        if c == '\'' {
            force_stress = true;
            continue;
        }
        out.push((c, force_stress || is_stressed_symbol(c)));
        force_stress = false;
    }
    out
}

fn special_phones(word: &str, kind: VoiceKind) -> Option<&'static str> {
    // Raw canonical phone strings (already reduced). Translation still applies.
    let s = match word {
        "и" => "$",
        "что" => "Sto",
        "чтобы" => "StobI",
        "конечно" => "k^NeSn@",
        "скучно" => "skuSn@",
        "счастье" => "WACTj4",
        "счёт" => "WOt",
        "дождь" => "doST",
        "вокзал" => "v^gzal",
        "сделать" => "wDel@T",
        "легко" => "L$xko",
        "мягко" => "MAxk@",
        "здравствуйте" => "zdrastvJjT4",
        "пожалуйста" => "p^Zalst@",
        "сегодня" => {
            if kind == VoiceKind::Kira {
                "C$voDN9"
            } else {
                "C$vodN9"
            }
        }
        "его" => "j$vo",
        "чего" => "Q$vo",
        "мягкий" => "MAXK$j",
        "@letter_и" => "i",
        "@letter_й" => "ikratk@$",
        _ => return None,
    };
    Some(s)
}

fn devoice_word_end_and_assimilate(phones: &mut Vec<char>) {
    fn voicing(c: char) -> Option<bool> {
        // Some(true) = voiced obstruent, Some(false) = voiceless obstruent,
        // None = sonorant/vowel.
        match c {
            'b' | 'B' | 'd' | 'D' | 'g' | 'G' | 'v' | 'V' | 'z' | 'w' | 'Z' => Some(true),
            'p' | 'P' | 't' | 'T' | 'k' | 'K' | 'f' | 'F' | 's' | 'C' | 'S' | 'c' | 'Q' | 'W'
            | 'x' | 'X' => Some(false),
            _ => None,
        }
    }
    fn to_voiced(c: char) -> char {
        match c {
            'p' => 'b',
            'P' => 'B',
            't' => 'd',
            'T' => 'D',
            'k' => 'g',
            'K' => 'G',
            'f' => 'v',
            'F' => 'V',
            's' => 'z',
            'C' => 'w',
            'S' => 'Z',
            _ => c,
        }
    }
    fn to_voiceless(c: char) -> char {
        match c {
            'b' => 'p',
            'B' => 'P',
            'd' => 't',
            'D' => 'T',
            'g' => 'k',
            'G' => 'K',
            'v' => 'f',
            'V' => 'F',
            'z' => 's',
            'w' => 'C',
            'Z' => 'S',
            _ => c,
        }
    }
    let n = phones.len();
    for i in (0..n).rev() {
        let c = phones[i];
        match voicing(c) {
            None => {}
            Some(voiced) => {
                if i + 1 == n {
                    if voiced {
                        phones[i] = to_voiceless(c);
                    }
                } else {
                    let nxt = phones[i + 1];
                    match voicing(nxt) {
                        Some(next_voiced) => {
                            // Russian /v/ does not trigger voicing of a preceding obstruent.
                            if matches!(nxt, 'v' | 'V') && !voiced {
                                // leave voiceless before v
                            } else if next_voiced && !voiced {
                                phones[i] = to_voiced(c);
                            } else if !next_voiced && voiced {
                                phones[i] = to_voiceless(c);
                            }
                        }
                        None => {}
                    }
                }
            }
        }
    }
    // Collapse identical adjacent consonants produced by assimilation/double letters.
    let mut out: Vec<char> = Vec::with_capacity(phones.len());
    for &c in phones.iter() {
        if let Some(&p) = out.last() {
            let cons = !is_vowel_symbol(c)
                && c != '@'
                && c != '^'
                && c != '$'
                && c != '4'
                && c != '9'
                && c != 'I'
                && c != 'J'
                && c != 'Y';
            if p == c && cons {
                continue;
            }
        }
        out.push(c);
    }
    *phones = out;
}

fn is_vowel_symbol(c: char) -> bool {
    matches!(
        c,
        'a' | 'A'
            | 'o'
            | 'O'
            | 'u'
            | 'U'
            | 'y'
            | 'i'
            | 'e'
            | 'E'
            | '@'
            | '^'
            | '$'
            | 'I'
            | 'J'
            | 'Y'
            | 'q'
            | '4'
            | '9'
    )
}

fn consonant_is_soft(chars: &[char], i: usize) -> bool {
    let c = chars[i];
    if is_always_hard(c) {
        return false;
    }
    if is_always_soft(c) {
        return true;
    }
    if let Some(&nxt) = chars.get(i + 1) {
        if nxt == 'ь' {
            return true;
        }
        if is_soft_vowel_after_consonant(nxt) {
            return true;
        }
        // Regressive softness assimilation for dental s/z before a soft dental.
        if matches!(c, 'с' | 'з') && is_consonant_letter(nxt) && !is_always_hard(nxt) {
            if consonant_is_soft(chars, i + 1)
                && matches!(nxt, 'с' | 'з' | 'н' | 'т' | 'д' | 'л' | 'р')
            {
                return true;
            }
        }
    }
    false
}

trait CyrillicUpperExt {
    fn is_cyrillic_upper(self) -> bool;
}
impl CyrillicUpperExt for char {
    fn is_cyrillic_upper(self) -> bool {
        self.is_uppercase() && ('\u{0410}'..='\u{042F}').contains(&self) || self == 'Ё'
    }
}

/// Single capital letters that are also ordinary Russian words (prepositions,
/// conjunctions, pronouns) keep their word pronunciation instead of a letter
/// name: "В Москве" is "в Москве", not "вэ Москве".
fn is_word_like_capital_letter(c: char) -> bool {
    matches!(c, 'А' | 'В' | 'И' | 'К' | 'О' | 'С' | 'У' | 'Я')
}

fn cyrillic_letter_name(c: char) -> &'static [&'static str] {
    match c {
        'А' => &["а"],
        'Б' => &["бэ"],
        'В' => &["вэ"],
        'Г' => &["гэ"],
        'Д' => &["дэ"],
        'Е' => &["е"],
        'Ё' => &["ё"],
        'Ж' => &["жэ"],
        'З' => &["зэ"],
        'И' => &["@letter_и"],
        'Й' => &["@letter_й"],
        'К' => &["ка"],
        'Л' => &["эл"],
        'М' => &["эм"],
        'Н' => &["эн"],
        'О' => &["о"],
        'П' => &["пэ"],
        'Р' => &["эр"],
        'С' => &["эс"],
        'Т' => &["тэ"],
        'У' => &["у"],
        'Ф' => &["эф"],
        'Х' => &["ха"],
        'Ц' => &["цэ"],
        'Ч' => &["че"],
        'Ш' => &["ша"],
        'Щ' => &["ща"],
        'Ъ' => &["твёрдый", "знак"],
        'Ы' => &["ы"],
        'Ь' => &["мягкий", "знак"],
        'Э' => &["э"],
        'Ю' => &["ю"],
        'Я' => &["я"],
        _ => &[],
    }
}

fn is_consonant_letter(c: char) -> bool {
    matches!(
        c,
        'п' | 'б'
            | 'т'
            | 'д'
            | 'к'
            | 'г'
            | 'ф'
            | 'в'
            | 'х'
            | 'с'
            | 'з'
            | 'м'
            | 'н'
            | 'л'
            | 'р'
            | 'ж'
            | 'ш'
            | 'ц'
            | 'ч'
            | 'щ'
            | 'й'
    )
}

fn consonant_symbol(c: char, soft: bool) -> char {
    match c {
        'п' => {
            if soft {
                'P'
            } else {
                'p'
            }
        }
        'б' => {
            if soft {
                'B'
            } else {
                'b'
            }
        }
        'т' => {
            if soft {
                'T'
            } else {
                't'
            }
        }
        'д' => {
            if soft {
                'D'
            } else {
                'd'
            }
        }
        'к' => {
            if soft {
                'K'
            } else {
                'k'
            }
        }
        'г' => {
            if soft {
                'G'
            } else {
                'g'
            }
        }
        'ф' => {
            if soft {
                'F'
            } else {
                'f'
            }
        }
        'в' => {
            if soft {
                'V'
            } else {
                'v'
            }
        }
        'х' => {
            if soft {
                'X'
            } else {
                'x'
            }
        }
        'с' => {
            if soft {
                'C'
            } else {
                's'
            }
        }
        'з' => {
            if soft {
                'w'
            } else {
                'z'
            }
        }
        'м' => {
            if soft {
                'M'
            } else {
                'm'
            }
        }
        'н' => {
            if soft {
                'N'
            } else {
                'n'
            }
        }
        'л' => {
            if soft {
                'L'
            } else {
                'l'
            }
        }
        'р' => {
            if soft {
                'R'
            } else {
                'r'
            }
        }
        'ж' => 'Z',
        'ш' => 'S',
        'ц' => 'c',
        'ч' => 'Q',
        'щ' => 'W',
        'й' => 'j',
        _ => '?',
    }
}

fn word_to_canonical_phones(
    lower_full: &str,
    kind: VoiceKind,
    dict: &Dictionary,
    prev: Option<&str>,
    next: Option<&str>,
) -> Vec<(char, bool)> {
    if let Some(raw) = dict.phones_for_normalized(lower_full) {
        return parse_phones_override(raw);
    }
    if let Some(raw) = special_phones(lower_full, kind) {
        return parse_phones_override(raw);
    }

    // Spelling rule for genitive -ого/-его (except adverb/lexical exceptions).
    let stress_vowel = stress_index_for(lower_full, dict, prev, next);
    let mut lower = lower_full.to_string();
    const OGO_EXCEPTIONS: &[&str] = &[
        "много",
        "немного",
        "строго",
        "дорого",
        "недорого",
        "долго",
        "надолго",
        "задолго",
        "полого",
        "убого",
        "убого",
        "итого",
        "того",
        "нога",
        "много",
    ];
    if (lower.ends_with("ого") || lower.ends_with("его"))
        && !OGO_EXCEPTIONS.contains(&lower.as_str())
    {
        // replace trailing "го" with "во" (char/byte-safe suffix removal)
        let keep = lower.len() - "го".len();
        lower.truncate(keep);
        lower.push_str("во");
    }

    let chars: Vec<char> = lower.chars().collect();
    let mut phones: Vec<char> = Vec::new();
    let mut vowel_idx = 0usize;
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        // Bigram сч / зч -> W (щ) when not already special-cased.
        if (c == 'с' || c == 'з') && chars.get(i + 1) == Some(&'ч') {
            phones.push('W');
            i += 2;
            continue;
        }
        if c == 'ь' || c == 'ъ' {
            i += 1;
            continue;
        }
        if !is_vowel_letter(c) {
            if is_consonant_letter(c) {
                let soft = consonant_is_soft(&chars, i);
                phones.push(consonant_symbol(c, soft));
            }
            i += 1;
            continue;
        }
        // Vowel letter.
        let stressed = vowel_idx == stress_vowel;
        let prev_char = if i > 0 { Some(chars[i - 1]) } else { None };
        let next_char = chars.get(i + 1).copied();
        let mut iotated = false;
        if is_iotated(c) {
            match prev_char {
                None => iotated = true,
                Some(p) if is_vowel_letter(p) || p == 'ь' || p == 'ъ' => iotated = true,
                _ => {}
            }
            // In -ия and similar endings the glide after и is not pronounced.
            if c == 'я' && prev_char == Some('и') {
                iotated = false;
            }
        }
        let mut soft_ctx = iotated;
        if !iotated {
            if let Some(p) = prev_char {
                if is_consonant_letter(p) {
                    soft_ctx = consonant_is_soft(&chars, i - 1);
                } else if p == 'ь' || p == 'ъ' || is_vowel_letter(p) {
                    soft_ctx = true;
                }
            } else if c == 'и' {
                // Word-initial и is a soft [i]/[ɪ]; only after always-hard
                // ж/ш/ц (and in loanword spellings) does it realise [ɨ].
                soft_ctx = true;
            }
        }
        if iotated {
            phones.push('j');
            soft_ctx = true;
        }
        // Determine hard/soft context for vowel reduction.
        let hard_ctx = !soft_ctx;
        let is_last_char = i + 1 == chars.len() && next_char.is_none();
        let sym = if stressed {
            match c {
                'а' | 'я' => {
                    if soft_ctx {
                        'A'
                    } else {
                        'a'
                    }
                }
                'о' | 'ё' => {
                    if soft_ctx {
                        'O'
                    } else {
                        'o'
                    }
                }
                'у' | 'ю' => {
                    if soft_ctx {
                        'U'
                    } else {
                        'u'
                    }
                }
                'ы' => 'y',
                'и' => {
                    if hard_ctx {
                        'y'
                    } else {
                        'i'
                    }
                }
                'е' => {
                    if hard_ctx {
                        'E'
                    } else {
                        'e'
                    }
                }
                'э' => 'E',
                _ => '?',
            }
        } else if soft_ctx {
            match c {
                'у' | 'ю' => 'Y',
                'е' | 'я' => {
                    if vowel_idx > stress_vowel {
                        if c == 'я' && is_last_char {
                            '9'
                        } else {
                            '4'
                        }
                    } else {
                        '$'
                    }
                }
                'и' => '$',
                'а' | 'о' | 'ё' => '$',
                _ => '$',
            }
        } else {
            match c {
                'а' | 'о' => {
                    if vowel_idx + 1 == stress_vowel {
                        '^'
                    } else {
                        '@'
                    }
                }
                'у' | 'ю' => 'J',
                'ы' => 'I',
                'е' | 'э' => 'I',
                'и' => 'I',
                'я' => {
                    if vowel_idx + 1 == stress_vowel {
                        '^'
                    } else {
                        '@'
                    }
                }
                _ => '@',
            }
        };
        phones.push(sym);
        vowel_idx += 1;
        i += 1;
    }
    devoice_word_end_and_assimilate(&mut phones);
    // Attach stress flag: stressed vowels are uppercase A/O/U/E or lowercase
    // stressed a/o/u/y/i/e. Other symbols (consonants/uppercase consonants)
    // are not stress carriers.
    phones
        .into_iter()
        .map(|c| (c, is_stressed_symbol(c)))
        .collect()
}

pub fn is_stressed_symbol(c: char) -> bool {
    matches!(c, 'a' | 'A' | 'o' | 'O' | 'u' | 'U' | 'y' | 'i' | 'e' | 'E')
}

fn translate_symbols_in_place(phones: &mut Vec<(char, bool)>, kind: VoiceKind) {
    for item in phones.iter_mut() {
        let (c, st) = *item;
        *item = match kind {
            VoiceKind::Yar => match c {
                '4' => ('$', false),
                '9' => {
                    if c == '9' {
                        // handled below to allow collapsing a preceding `$`
                        (c, st)
                    } else {
                        (c, st)
                    }
                }
                _ => (c, st),
            },
            VoiceKind::Mila => match c {
                '4' => ('$', false),
                '9' => ('^', false),
                _ => (c, st),
            },
            VoiceKind::Kira => match c {
                '4' => ('I', false),
                '9' => ('^', false),
                'A' => ('a', st),
                'O' => ('o', st),
                'U' => ('u', st),
                'E' => ('e', st),
                'I' => ('Y', false),
                'J' | 'Y' => ('U', false),
                _ => (c, st),
            },
        };
    }
    // Yar `9` collapses a preceding `$` into a posttonic `q`.
    if kind == VoiceKind::Yar {
        let mut w = 0usize;
        let n = phones.len();
        for r in 0..n {
            let (mut c, st) = phones[r];
            if c == '9' {
                if w > 0 && phones[w - 1].0 == '$' {
                    phones[w - 1] = ('q', false);
                    continue;
                }
                c = '$';
            }
            phones[w] = (c, st);
            w += 1;
        }
        phones.truncate(w);
    }
}

fn pause_for_punct(c: char, seq: usize) -> u32 {
    let base = match c {
        ',' => 203,
        ';' | ':' => 203,
        '.' => 205,
        '!' => 205,
        '?' => 245,
        '…' => 330,
        '—' | '-' => 70,
        _ => return 0,
    };
    // Deterministic natural variation in punctuation pauses (+-3 %, tight:
    // comma and sentence pauses stay near 201-210 ms).
    let h = ((seq.wrapping_mul(1103515245).wrapping_add(12345) >> 16) & 255) as i32;
    let factor = 0.97 + 0.06 * (h as f32 / 255.0);
    (base as f32 * factor).round().max(40.0) as u32
}

const DIGIT_WORDS: [&str; 10] = [
    "ноль",
    "один",
    "два",
    "три",
    "четыре",
    "пять",
    "шесть",
    "семь",
    "восемь",
    "девять",
];

fn sub1000(n: u64, female_forms: bool) -> Vec<String> {
    const UNITS: [&str; 20] = [
        "ноль",
        "один",
        "два",
        "три",
        "четыре",
        "пять",
        "шесть",
        "семь",
        "восемь",
        "девять",
        "десять",
        "одиннадцать",
        "двенадцать",
        "тринадцать",
        "четырнадцать",
        "пятнадцать",
        "шестнадцать",
        "семнадцать",
        "восемнадцать",
        "девятнадцать",
    ];
    const TENS: [&str; 10] = [
        "",
        "",
        "двадцать",
        "тридцать",
        "сорок",
        "пятьдесят",
        "шестьдесят",
        "семьдесят",
        "восемьдесят",
        "девяносто",
    ];
    const HUNDREDS: [&str; 10] = [
        "",
        "сто",
        "двести",
        "триста",
        "четыреста",
        "пятьсот",
        "шестьсот",
        "семьсот",
        "восемьсот",
        "девятьсот",
    ];
    let mut v = Vec::new();
    let h = (n / 100) as usize;
    if h > 0 {
        v.push(HUNDREDS[h].to_string());
    }
    let r = n % 100;
    if r < 20 {
        if r > 0 {
            let mut w = UNITS[r as usize].to_string();
            if female_forms && r == 1 {
                w = "одна".into();
            } else if female_forms && r == 2 {
                w = "две".into();
            }
            v.push(w);
        }
    } else {
        let t = (r / 10) as usize;
        v.push(TENS[t].to_string());
        let u = (r % 10) as usize;
        if u > 0 {
            let mut w = UNITS[u].to_string();
            if female_forms && u == 1 {
                w = "одна".into();
            } else if female_forms && u == 2 {
                w = "две".into();
            }
            v.push(w);
        }
    }
    v
}

fn plural_form(n: u64, one: &'static str, two: &'static str, five: &'static str) -> &'static str {
    let n100 = n % 100;
    let n10 = n % 10;
    if (11..=14).contains(&n100) {
        five
    } else if n10 == 1 {
        one
    } else if (2..=4).contains(&n10) {
        two
    } else {
        five
    }
}

fn digits_to_words(digits: &str) -> String {
    digits
        .chars()
        .filter(|c| c.is_ascii_digit())
        .map(|c| DIGIT_WORDS[(c as u8 - b'0') as usize])
        .collect::<Vec<_>>()
        .join(" ")
}

fn number_to_words_ex(n: u64, feminine_last: bool) -> String {
    if n == 0 {
        return "ноль".into();
    }
    if n >= 1_000_000_000_000 {
        return digits_to_words(&n.to_string());
    }
    let mut words: Vec<String> = Vec::new();
    let mut rest = n;
    for &(div, one, two, five, fem) in &[
        (
            1_000_000_000u64,
            "миллиард",
            "миллиарда",
            "миллиардов",
            false,
        ),
        (1_000_000u64, "миллион", "миллиона", "миллионов", false),
        (1000u64, "тысяча", "тысячи", "тысяч", true),
    ] {
        let q = rest / div;
        rest %= div;
        if q > 0 {
            words.extend(sub1000(q, fem));
            words.push(plural_form(q, one, two, five).to_string());
        }
    }
    if rest > 0 {
        words.extend(sub1000(rest, feminine_last));
    }
    words.join(" ")
}

fn number_to_words(n: u64) -> String {
    number_to_words_ex(n, false)
}

fn ordinal_neuter(day: u32) -> String {
    const LT20: [&str; 20] = [
        "нулевое",
        "первое",
        "второе",
        "третье",
        "четвёртое",
        "пятое",
        "шестое",
        "седьмое",
        "восьмое",
        "девятое",
        "десятое",
        "одиннадцатое",
        "двенадцатое",
        "тринадцатое",
        "четырнадцатое",
        "пятнадцатое",
        "шестнадцатое",
        "семнадцатое",
        "восемнадцатое",
        "девятнадцатое",
    ];
    const UNIT: [&str; 10] = [
        "",
        "первое",
        "второе",
        "третье",
        "четвёртое",
        "пятое",
        "шестое",
        "седьмое",
        "восьмое",
        "девятое",
    ];
    if day < 20 {
        return LT20[day as usize].into();
    }
    let tens = day / 10 * 10;
    let unit = day % 10;
    let tens_word = match tens {
        20 => "двадцатое",
        30 => "тридцатое",
        _ => return number_to_words(day as u64),
    };
    if unit == 0 {
        tens_word.into()
    } else {
        format!(
            "{} {}",
            match tens {
                20 => "двадцать",
                30 => "тридцать",
                _ => "",
            },
            UNIT[unit as usize]
        )
    }
}

fn ordinal_genitive(day: u32) -> String {
    const LT20: [&str; 20] = [
        "",
        "первого",
        "второго",
        "третьего",
        "четвёртого",
        "пятого",
        "шестого",
        "седьмого",
        "восьмого",
        "девятого",
        "десятого",
        "одиннадцатого",
        "двенадцатого",
        "тринадцатого",
        "четырнадцатого",
        "пятнадцатого",
        "шестнадцатого",
        "семнадцатого",
        "восемнадцатого",
        "девятнадцатого",
    ];
    const UNIT: [&str; 10] = [
        "",
        "первого",
        "второго",
        "третьего",
        "четвёртого",
        "пятого",
        "шестого",
        "седьмого",
        "восьмого",
        "девятого",
    ];
    if day < 20 {
        return LT20[day as usize].into();
    }
    let tens = day / 10 * 10;
    let unit = day % 10;
    let tens_card = match tens {
        20 => "двадцать",
        30 => "тридцать",
        40 => "сорок",
        50 => "пятьдесят",
        60 => "шестьдесят",
        70 => "семьдесят",
        80 => "восемьдесят",
        90 => "девяносто",
        _ => return number_to_words(day as u64),
    };
    if unit == 0 {
        let exact = match tens {
            20 => "двадцатого",
            30 => "тридцатого",
            40 => "сорокового",
            50 => "пятидесятого",
            60 => "шестидесятого",
            70 => "семидесятого",
            80 => "восьмидесятого",
            90 => "девяностого",
            _ => "",
        };
        exact.into()
    } else {
        format!("{} {}", tens_card, UNIT[unit as usize])
    }
}

fn year_genitive(year: u32) -> String {
    if year == 2000 {
        return "две тысячи".into();
    }
    if (2001..=2099).contains(&year) {
        return format!("две тысячи {}", ordinal_genitive(year - 2000));
    }
    if year == 1900 {
        return "тысяча девятисотого".into();
    }
    if (1901..=1999).contains(&year) {
        return format!("тысяча девятьсот {}", ordinal_genitive(year - 1900));
    }
    number_to_words(year as u64)
}

fn month_genitive(m: u32) -> Option<&'static str> {
    Some(match m {
        1 => "января",
        2 => "февраля",
        3 => "марта",
        4 => "апреля",
        5 => "мая",
        6 => "июня",
        7 => "июля",
        8 => "августа",
        9 => "сентября",
        10 => "октября",
        11 => "ноября",
        12 => "декабря",
        _ => return None,
    })
}

fn date_to_words(day: u32, month: u32, year: u32) -> Option<String> {
    let m = month_genitive(month)?;
    if !(1..=31).contains(&day) {
        return None;
    }
    Some(format!(
        "{} {} {} года",
        ordinal_neuter(day),
        m,
        year_genitive(year)
    ))
}

fn time_to_words(h: u32, m: u32) -> Option<String> {
    if h > 23 || m > 59 {
        return None;
    }
    let mut parts = vec![
        number_to_words(h as u64),
        plural_form(h as u64, "час", "часа", "часов").to_string(),
    ];
    if m > 0 {
        parts.push(number_to_words_ex(m as u64, true));
        parts.push(plural_form(m as u64, "минута", "минуты", "минут").to_string());
    }
    Some(parts.join(" "))
}

fn percent_form(n: u64) -> &'static str {
    plural_form(n, "процент", "процента", "процентов")
}

fn parse_digit_run(chars: &[char], mut i: usize) -> usize {
    while i < chars.len() && chars[i].is_ascii_digit() {
        i += 1;
    }
    i
}

/// Try to interpret a numeric expression starting at `i`. Returns the spoken
/// expansion and the number of characters consumed.
fn match_number(chars: &[char], i: usize, dict: &Dictionary) -> Option<(String, usize)> {
    let n = chars.len();
    if i >= n || !chars[i].is_ascii_digit() {
        return None;
    }
    let d1e = parse_digit_run(chars, i);
    let d1: String = chars[i..d1e].iter().collect();
    // Date DD.MM.YYYY (or DD.MM.YY).
    if d1e < n && chars[d1e] == '.' && d1e + 1 < n && chars[d1e + 1].is_ascii_digit() {
        let d2e = parse_digit_run(chars, d1e + 1);
        if d2e < n && chars[d2e] == '.' && d2e + 1 < n && chars[d2e + 1].is_ascii_digit() {
            let d3e = parse_digit_run(chars, d2e + 1);
            let len3 = d3e - (d2e + 1);
            if (1..=2).contains(&(d1e - i)) && (1..=2).contains(&(d2e - (d1e + 1))) && len3 >= 2 {
                let day = d1.parse::<u32>().ok();
                let mon: String = chars[d1e + 1..d2e].iter().collect();
                let mon = mon.parse::<u32>().ok();
                let yr_s: String = chars[d2e + 1..d3e].iter().collect();
                let mut yr = yr_s.parse::<u32>().ok();
                if let Some(y) = yr {
                    if len3 == 2 && y < 100 {
                        yr = Some(2000 + y);
                    }
                }
                if let (Some(d), Some(m), Some(y)) = (day, mon, yr) {
                    if let Some(exp) = date_to_words(d, m, y) {
                        let raw: String = chars[i..d3e].iter().collect();
                        let out = dict.number_raw(&raw).map(str::to_string).unwrap_or(exp);
                        return Some((out, d3e - i));
                    }
                }
            }
        }
    }
    // Time HH:MM.
    if (d1e - i) <= 2
        && d1e < n
        && chars[d1e] == ':'
        && d1e + 1 < n
        && chars[d1e + 1].is_ascii_digit()
    {
        let d2e = parse_digit_run(chars, d1e + 1);
        if d2e - (d1e + 1) == 2 {
            if let (Ok(h), Ok(m)) = (
                d1.parse::<u32>(),
                chars[d1e + 1..d2e]
                    .iter()
                    .collect::<String>()
                    .parse::<u32>(),
            ) {
                if let Some(exp) = time_to_words(h, m) {
                    let raw: String = chars[i..d2e].iter().collect();
                    let out = dict.number_raw(&raw).map(str::to_string).unwrap_or(exp);
                    return Some((out, d2e - i));
                }
            }
        }
    }
    // Decimal or integer (with optional percent sign).
    let mut end = d1e;
    let mut exp;
    let mut int_val: Option<u64> = d1.parse::<u64>().ok();
    let is_decimal =
        end + 1 < n && (chars[end] == '.' || chars[end] == ',') && chars[end + 1].is_ascii_digit();
    let mut raw_end = end;
    if is_decimal {
        let fstart = end + 1;
        let fend = parse_digit_run(chars, fstart);
        let frac: String = chars[fstart..fend].iter().collect();
        exp = format!(
            "{} запятая {}",
            int_val
                .map(number_to_words)
                .unwrap_or_else(|| digits_to_words(&d1)),
            digits_to_words(&frac)
        );
        raw_end = fend;
        end = fend;
    } else if let Some(v) = int_val {
        let raw: String = chars[i..end].iter().collect();
        exp = dict
            .number_override(&raw, v)
            .map(str::to_string)
            .unwrap_or_else(|| number_to_words(v));
    } else {
        exp = digits_to_words(&d1);
    }
    if end < n && chars[end] == '%' {
        let n_for_form = int_val.get_or_insert(0);
        exp.push(' ');
        exp.push_str(percent_form(*n_for_form));
        end += 1;
        raw_end = end;
    }
    let raw: String = chars[i..raw_end].iter().collect();
    if let Some(o) = dict.number_raw(&raw) {
        exp = o.to_string();
    }
    Some((exp, end - i))
}

fn expand_builtin_abbreviations(text: &str) -> String {
    use std::sync::OnceLock;
    static BUILTIN: OnceLock<Dictionary> = OnceLock::new();
    let d = BUILTIN.get_or_init(|| {
        let mut d = Dictionary::new();
        let _ = d.parse_into(
            "abbrev т.д. так далее\n\
             abbrev т.п. тому подобное\n\
             abbrev т.е. то есть\n\
             abbrev т.к. так как\n\
             abbrev др. другие\n\
             abbrev пр. прочее\n\
             abbrev см. смотри\n\
             abbrev ср. сравни\n\
             abbrev гг. годы\n\
             abbrev г. год\n\
             abbrev вв. века\n\
             abbrev в. век\n\
             abbrev РФ Российская Федерация\n\
             abbrev СССР эс эс эс эр\n\
             abbrev США сэ шэ а\n\
             abbrev ЕС Европейский союз\n\
             abbrev ООН о о эн\n\
             abbrev МГУ эм гэ у\n",
        );
        d
    });
    d.expand_abbreviations(text)
}

pub fn text_to_utterance(text: &str, kind: VoiceKind) -> Utterance {
    let empty = Dictionary::new();
    text_to_utterance_with_dict(text, kind, &empty)
}

pub fn text_to_utterance_with_dict(text: &str, kind: VoiceKind, dict: &Dictionary) -> Utterance {
    let mut utt = Utterance {
        syms: Vec::new(),
        stress: Vec::new(),
        pause_after: Vec::new(),
        f0_st: Vec::new(),
        lengthen: Vec::new(),
        word_start: Vec::new(),
        question: false,
    };
    let expanded = expand_builtin_abbreviations(&dict.expand_abbreviations(text));
    let chars: Vec<char> = expanded.chars().collect();
    // (word, pause_after_ms)
    let mut words: Vec<(String, u32)> = Vec::with_capacity(16);
    let mut i = 0usize;
    let mut punct_seq = 0usize;
    let n = chars.len();
    while i < n {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
            continue;
        }
        if c.is_alphabetic() {
            let st = i;
            // Keep hyphens inside words (Санкт-Петербурге, что-то) instead of
            // emitting a dash pause or splitting pronunciation lookup.
            while i < n {
                if chars[i].is_alphabetic() {
                    i += 1;
                } else if chars[i] == '-' && i > st && i + 1 < n && chars[i + 1].is_alphabetic() {
                    i += 1;
                } else {
                    break;
                }
            }
            let word: String = chars[st..i].iter().collect();
            // A standalone capital Cyrillic letter is read by its letter name
            // (e.g. "М" -> "эм"), matching natural Russian reading.  Lowercase
            // single-letter words (в, к, с, и, я, ...) remain ordinary words.
            let mut wch = word.chars();
            if word.chars().count() == 1
                && c.is_uppercase()
                && c.is_cyrillic_upper()
                && !is_word_like_capital_letter(c)
            {
                for tok in cyrillic_letter_name(c) {
                    words.push((tok.to_string(), 0));
                }
            } else {
                let _ = &mut wch;
                words.push((word, 0));
            }
            continue;
        }
        let sign_negative = c == '-'
            && i + 1 < n
            && chars[i + 1].is_ascii_digit()
            && (i == 0 || !chars[i - 1].is_alphanumeric());
        let sign_positive = c == '+' && i + 1 < n && chars[i + 1].is_ascii_digit();
        if c.is_ascii_digit() || sign_negative || sign_positive {
            let start = if sign_negative || sign_positive {
                i + 1
            } else {
                i
            };
            if let Some((exp, used)) = match_number(&chars, start, dict) {
                let prefix = if sign_negative {
                    "минус "
                } else if sign_positive {
                    "плюс "
                } else {
                    ""
                };
                let full = format!("{prefix}{exp}");
                let pieces: Vec<&str> = full.split_whitespace().collect();
                for piece in pieces {
                    words.push((piece.to_string(), 0));
                }
                i = start + used;
            } else {
                i += 1;
            }
            continue;
        }
        // Punctuation/symbol: attach its pause to the previous word.
        let p = pause_for_punct(c, punct_seq);
        if p > 0 {
            punct_seq += 1;
            if let Some(last) = words.last_mut() {
                last.1 = last.1.max(p);
            }
        }
        i += 1;
    }

    // Trailing silence after final sentence punctuation is ~255 ms
    // (measured spans 254-288 ms).
    let tail_trim = text.trim_end();
    if tail_trim.ends_with(['.', '!', '?']) {
        if let Some(last) = words.last_mut() {
            last.1 = last.1.max(255);
        }
    }

    let lowers: Vec<String> = words.iter().map(|w| w.0.to_lowercase()).collect();
    let mut canon: Vec<Vec<(char, bool)>> = Vec::with_capacity(words.len());
    for idx in 0..words.len() {
        let prev = if idx > 0 {
            Some(words[idx - 1].0.as_str())
        } else {
            None
        };
        let next = if idx + 1 < words.len() {
            Some(words[idx + 1].0.as_str())
        } else {
            None
        };
        canon.push(word_to_canonical_phones(
            &lowers[idx],
            kind,
            dict,
            prev,
            next,
        ));
    }
    // Cross-word voicing sandhi for single-letter prepositions/conjunctions
    // that were devoiced as isolated words: "в Москве" [v], "в парк" [f],
    // "с братом" [z], "к дому" [g].  Only regressive voicing is applied.
    fn is_voiceless_obstruent(c: char) -> bool {
        matches!(
            c,
            'p' | 'P'
                | 't'
                | 'T'
                | 'k'
                | 'K'
                | 'f'
                | 'F'
                | 's'
                | 'C'
                | 'S'
                | 'x'
                | 'X'
                | 'c'
                | 'Q'
                | 'W'
                | 'h'
                | '?'
        )
    }
    fn is_voiced_obstruent(c: char) -> bool {
        matches!(
            c,
            'b' | 'B' | 'd' | 'D' | 'g' | 'G' | 'v' | 'V' | 'z' | 'w' | 'Z'
        )
    }
    for idx in 0..canon.len().saturating_sub(1) {
        let prep = lowers[idx].as_str();
        let Some(&(first, _)) = canon[idx + 1].first() else {
            continue;
        };
        let Some(last) = canon[idx].last_mut() else {
            continue;
        };
        match prep {
            "в" => {
                if last.0 == 'f' && !is_voiceless_obstruent(first) {
                    last.0 = 'v';
                }
            }
            "с" => {
                if last.0 == 's' && is_voiced_obstruent(first) && !matches!(first, 'v' | 'V') {
                    last.0 = 'z';
                }
            }
            "к" => {
                if last.0 == 'k' && is_voiced_obstruent(first) {
                    last.0 = 'g';
                }
            }
            _ => {}
        }
    }
    for idx in 0..words.len() {
        let mut phones = std::mem::take(&mut canon[idx]);
        translate_symbols_in_place(&mut phones, kind);
        let nphones = phones.len();
        for (j, (ch, st)) in phones.into_iter().enumerate() {
            utt.syms.push(ch as u8);
            utt.stress.push(st);
            utt.word_start.push(j == 0);
            let p = if j + 1 == nphones { words[idx].1 } else { 0 };
            utt.pause_after.push(p);
        }
    }
    compute_prosody(&mut utt, text, kind);
    utt
}

fn compute_prosody(utt: &mut Utterance, text: &str, kind: VoiceKind) {
    let n = utt.syms.len();
    utt.f0_st = vec![0.0; n];
    utt.lengthen = vec![1.0; n];
    if n == 0 {
        return;
    }
    let trimmed =
        text.trim_end_matches(|c: char| c.is_whitespace() || c == '"' || c == '»' || c == ')');
    utt.question = trimmed.ends_with('?');
    // Split into phrases at pauses that are not pauses inside a word.
    let mut start = 0usize;
    let mut phrases: Vec<(usize, usize)> = Vec::new();
    for i in 0..n {
        if utt.pause_after[i] >= 90 || i + 1 == n {
            phrases.push((start, i));
            start = i + 1;
        }
    }
    let is_question = utt.question;
    let n_phr = phrases.len();
    // Short comma/semicolon-separated list items ("Один, два, три." and number
    // lists) are each only a few phones long; the normal per-phrase
    // declination resets at every item and leaves the list pitch range flat.
    // Model list intonation instead: a low onset before the accent, a clear
    // accent peak on each stressed vowel, and a low phrase-final tail.
    let list_like = !is_question && n_phr >= 2 && phrases.iter().all(|&(a, b)| b + 1 - a <= 7);
    // Voice-calibrated final-rise excursion (semitones).  The three voices
    // have different declination ranges: Kira and Mila need a wider terminal
    // rise while Yar needs only a small extension to preserve its already-wide
    // contour.
    let mut question_rise: f32 = match kind {
        VoiceKind::Yar => 5.1,
        VoiceKind::Kira => 8.0,
        VoiceKind::Mila => 12.0,
    };
    // Multi-phrase questions ("Вы уверены, что ...?") carry the lexical
    // question contour on the first phrase too; the final rise is smaller
    // there, matching the calibrated multi-phrase range (2 st less excursion).
    if n_phr > 1 {
        question_rise = (question_rise - 2.0).max(2.0);
    }
    for (pi, &(a, b)) in phrases.iter().enumerate() {
        let len = (b + 1 - a).max(1) as f32;
        let mut stressed: Vec<usize> = Vec::new();
        for i in a..=b {
            if utt.stress[i] {
                stressed.push(i);
            }
        }
        let first_stress = stressed.first().copied();
        let last_stress = stressed.last().copied();
        // Phrase declination: wider than the original monotone contour, with
        // a slight convex shape (slower fall near the start, steeper near the
        // phrase end), matching natural statement declination.
        // Statement phrases step down across the utterance so multi-sentence
        // text does not reset to the same high onset at every pause.  Female
        // voices already span a reference-like range and take a gentler step.
        let downstep = if is_question || list_like || n_phr <= 2 {
            0.0
        } else {
            match kind {
                VoiceKind::Yar | VoiceKind::Kira => 0.42 * pi as f32,
                VoiceKind::Mila => 0.14 * pi as f32,
            }
        };
        let decl = if is_question {
            2.15
        } else {
            match kind {
                VoiceKind::Kira if n_phr <= 2 && !text.contains('!') => 2.15,
                VoiceKind::Kira => 2.65,
                VoiceKind::Yar => 2.25,
                VoiceKind::Mila => 2.15,
            }
        };
        // An exclamatory first phrase carries a lifted onset and first accent.
        let exclaim = !is_question && !list_like && pi == 0 && text.contains('!');
        let (exclaim_start, exclaim_accent) = match kind {
            VoiceKind::Yar => (0.45, 0.0),
            VoiceKind::Kira => (0.50, 0.25),
            VoiceKind::Mila => (0.15, 0.05),
        };
        for i in a..=b {
            let t = (i - a) as f32 / len.max(1.0);
            let curve = 0.35 * t * (1.0 - t);
            // Statements start higher and fall across the phrase; questions
            // keep the lower neutral start because their terminal rise is
            // applied separately.
            let start = if is_question {
                0.35
            } else {
                0.75 - downstep + if exclaim { exclaim_start } else { 0.0 }
            };
            let mut st = start - decl * t + curve;
            if utt.stress[i] {
                st += 0.55;
                if Some(i) == first_stress {
                    st += 0.20 + if exclaim { exclaim_accent } else { 0.0 };
                }
                if Some(i) == last_stress && !(is_question && pi + 1 == n_phr) {
                    st += 0.22;
                }
            }
            // Secondary phrase accents on non-initial/non-final stressed
            // vowels give the contour more natural excursions.
            if utt.stress[i] && Some(i) != first_stress && Some(i) != last_stress {
                st += 0.18;
            }
            // Cap the base declination/accent contour everywhere (including
            // non-final phrases of a question) so only the terminal question
            // rise exceeds 0.95 st; otherwise earlier phrase accents leak into
            // the PSOLA question-contour trigger and cause mid-phrase pitch
            // spikes (question_long overshoot).
            if is_question {
                st = st.min(0.95);
            }
            // Final question: the rise peaks on the last stressed vowel and
            // holds through the unstressed tail (rather than only on the very
            // last phone), with a short lead-in from the two preceding phones.
            if is_question && pi + 1 == n_phr {
                if let Some(ls) = last_stress {
                    let d = i as isize - ls as isize;
                    let rise = if d >= 0 {
                        (1.0 - 0.025 * d as f32).max(0.90)
                    } else if d == -1 {
                        0.50
                    } else if d == -2 {
                        0.22
                    } else {
                        0.0
                    };
                    st += question_rise * rise;
                } else if i + 3 >= b {
                    let span = ((b + 1) as isize - (i as isize)).max(1) as f32;
                    let rise = (1.0 - (span - 1.0) / 4.0).clamp(0.0, 1.0);
                    st += question_rise * rise;
                }
            }
            utt.f0_st[i] = st;
        }
        if list_like {
            let bias = match pi % 3 {
                0 => 0.20,
                1 => -0.30,
                _ => 0.10,
            };
            for i in a..=b {
                let mut st = bias - 1.00;
                if utt.stress[i] {
                    st = bias + 1.25;
                } else if i == b && b > a {
                    st = bias - 0.30;
                }
                utt.f0_st[i] = st;
            }
        }
        // Phrase-final lengthening plus small deterministic duration variation
        // to avoid uniformly templated phone lengths in selection targets.
        let last = b;
        let final_factor = if is_question && pi + 1 == n_phr {
            1.45
        } else {
            1.7
        };
        utt.lengthen[last] = utt.lengthen[last].max(final_factor);
        if let Some(v) = last_stress {
            utt.lengthen[v] = utt.lengthen[v].max(1.14);
        }
        for i in a..=b {
            let h = ((i.wrapping_mul(2654435761usize).wrapping_add(pi * 97 + 17) >> 16) & 255)
                as f32
                / 255.0;
            utt.lengthen[i] *= 0.96 + 0.08 * h;
        }
    }
    // Short number lists are paced differently per voice: Yar's item
    // durations run slightly long against the reference, Kira's slightly short.
    if list_like && n <= 16 {
        let pace = match kind {
            VoiceKind::Yar => 0.92,
            VoiceKind::Kira => 1.12,
            VoiceKind::Mila => 1.0,
        };
        for l in utt.lengthen.iter_mut() {
            *l *= pace;
        }
    }
}

pub fn debug_phones(utt: &Utterance) -> Vec<DebugPhone> {
    utt.syms
        .iter()
        .enumerate()
        .map(|(i, &s)| DebugPhone {
            sym: s as char,
            stress: utt.stress[i],
            pause_ms: utt.pause_after[i],
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn phones(text: &str, kind: VoiceKind) -> String {
        let u = text_to_utterance(text, kind);
        u.syms.iter().map(|&b| b as char).collect()
    }

    #[test]
    fn test_phrase_words_yar() {
        assert_eq!(phones("Привет", VoiceKind::Yar), "pR$Vet");
        assert_eq!(phones("Это", VoiceKind::Yar), "Et@");
        assert_eq!(phones("проверка", VoiceKind::Yar), "pr^Verk@");
        assert_eq!(phones("русского", VoiceKind::Yar), "rusk@v@");
        assert_eq!(phones("голоса", VoiceKind::Yar), "gol@s@");
        assert_eq!(phones("Яр", VoiceKind::Yar), "jAr");
        assert_eq!(phones("Кира", VoiceKind::Yar), "Kir@");
        assert_eq!(phones("Мила", VoiceKind::Yar), "Mil@");
        assert_eq!(phones("Один", VoiceKind::Yar), "^Din");
        assert_eq!(phones("два", VoiceKind::Yar), "dva");
        assert_eq!(phones("три", VoiceKind::Yar), "tRi");
    }

    #[test]
    fn numbers_dates_times_percent_and_dictionary() {
        let d = Dictionary::new();
        let phones = |t: &str| {
            text_to_utterance_with_dict(t, VoiceKind::Yar, &d)
                .syms
                .iter()
                .map(|&b| b as char)
                .collect::<String>()
        };
        assert_eq!(
            phones("27.12.2026"),
            "dvatc@TC$Dmoj$D$kabR$dVetyC$Q$dvatc@TSIstov@god@"
        );
        assert_eq!(phones("12:45"), "dV$natc@TQ$sofsor@kPATM$nut");
        assert_eq!(phones("12,5%"), "dV$natc@Tz@P$taj$PATpr@cIntof");
        assert_eq!(phones("2026 год"), "dVetyC$Q$dvatc@TSECTgot");
        assert_eq!(phones("42"), "sor@kdva");
        assert_eq!(phones("и т.д."), "$takd^Lej$");
        assert_eq!(phones("и"), "$");
        assert!(phones("интересную").starts_with('$'));
        assert_eq!(phones("1000000"), phones("один миллион"));

        let mut custom = Dictionary::new();
        custom
            .parse_into(
                "stress замок 0 next=стоит\nstress замок 1\nnumber 2026=ответ\nabbrev т.д. брат\n",
            )
            .unwrap();
        let utt = text_to_utterance_with_dict("замок стоит", VoiceKind::Yar, &custom);
        let syl_stress: Vec<bool> = debug_phones(&utt)
            .iter()
            .filter(|p| matches!(p.sym, 'a' | 'o' | 'e' | 'i' | 'u' | 'y'))
            .map(|p| p.stress)
            .collect();
        assert_eq!(syl_stress.iter().filter(|&&x| x).count(), 2);
        assert!(syl_stress[0], "contextual stress on first syllable");
        let p2026 = text_to_utterance_with_dict("2026", VoiceKind::Yar, &custom);
        let ps: String = p2026.syms.iter().map(|&b| b as char).collect();
        assert_eq!(ps, phones("ответ"), "number override used: {ps}");
        let ab = text_to_utterance_with_dict("и т.д.", VoiceKind::Yar, &custom);
        let ab_phones: String = ab.syms.iter().map(|&b| b as char).collect();
        let ab_expected: String = text_to_utterance("и брат", VoiceKind::Yar)
            .syms
            .iter()
            .map(|&b| b as char)
            .collect();
        assert_eq!(ab_phones, ab_expected);
    }

    #[test]
    fn standalone_capital_letter_names() {
        assert_eq!(phones("М Мила", VoiceKind::Mila), "EmMil@");
        assert_eq!(phones("М Мила", VoiceKind::Yar), "EmMil@");
        // Kira's symbol profile maps the stressed /e/ phone to lowercase e.
        assert_eq!(phones("М Мила", VoiceKind::Kira), "emMil@");
        // Lowercase single-letter words and word-like capitals (prepositions,
        // conjunctions, pronouns) stay ordinary words; other capitals use
        // their letter name.
        assert_eq!(phones("в", VoiceKind::Mila), "f");
        assert_eq!(phones("В Москве", VoiceKind::Mila), "vmoskV$");
        assert_eq!(phones("С Кирой", VoiceKind::Mila), "sKir@j");
    }

    #[test]
    fn question_intonation_rise_and_pauses() {
        let st = text_to_utterance("Сегодня хорошая погода.", VoiceKind::Kira);
        let q = text_to_utterance("Сегодня хорошая погода?", VoiceKind::Kira);
        assert!(!st.question && q.question);
        assert!(st.f0_st.iter().all(|&x| x < 1.7));
        assert!(st.f0_st.iter().any(|&x| x > 1.0));
        let tail = &q.f0_st[q.f0_st.len().saturating_sub(3)..];
        assert!(tail.iter().copied().fold(0.0f32, f32::max) > 3.0);
        assert!(*st.pause_after.last().unwrap() >= 200);
        assert!(*q.pause_after.last().unwrap() >= 200);
        let multi = text_to_utterance("Привет! Как дела?", VoiceKind::Mila);
        let cut = multi.pause_after.iter().position(|&p| p >= 90).unwrap();
        assert!(multi.f0_st[..cut].iter().all(|&x| x < 1.0));
        assert!(multi.f0_st[multi.f0_st.len() - 1] > 2.5);
    }

    #[test]
    fn test_phrase_words_mila_kira() {
        assert_eq!(phones("Привет", VoiceKind::Mila), "pR$Vet");
        assert_eq!(phones("Это", VoiceKind::Mila), "Et@");
        assert_eq!(phones("Кира", VoiceKind::Mila), "Kir@");
        assert_eq!(phones("линия", VoiceKind::Mila), "LiN$^");
        assert_eq!(phones("Россия", VoiceKind::Mila), "r^Ci^");
        assert_eq!(phones("сегодня", VoiceKind::Mila), "C$vodN^");
        assert_eq!(phones("Привет", VoiceKind::Kira), "pR$Vet");
        assert_eq!(phones("Это", VoiceKind::Kira), "et@");
        assert_eq!(phones("Кира", VoiceKind::Kira), "Kir@");
        assert_eq!(phones("Яр", VoiceKind::Kira), "jar");
        assert_eq!(phones("Мила", VoiceKind::Kira), "Mil@");
        assert_eq!(phones("сегодня", VoiceKind::Kira), "C$voDN^");
        assert_eq!(phones("восемь", VoiceKind::Kira), "voCIM");
        assert_eq!(phones("учебник", VoiceKind::Kira), "UQebN$k");
        assert_eq!(phones("счастье", VoiceKind::Kira), "WaCTjI");
        assert_eq!(phones("здравствуйте", VoiceKind::Kira), "zdrastvUjTI");
        assert_eq!(phones("музыка", VoiceKind::Kira), "muzYk@");
        assert_eq!(phones("муравей", VoiceKind::Kira), "mUr^Vej");
    }
}
