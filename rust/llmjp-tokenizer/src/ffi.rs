use crate::{ChatFormatOptions, ChatMessage, HarmonyStreamParser, LlmjpTokenizer};
use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::ptr;
use std::slice;

/// Opaque handle for Swift / C callers.
pub struct LlmjpTokenizerHandle {
    inner: LlmjpTokenizer,
}

pub struct LlmjpStreamHandle {
    inner: HarmonyStreamParser,
}

#[repr(C)]
pub struct LlmjpTokenArray {
    pub data: *mut u32,
    pub len: usize,
}

#[no_mangle]
pub extern "C" fn llmjp_tok_create_from_file(path: *const c_char) -> *mut LlmjpTokenizerHandle {
    if path.is_null() {
        return ptr::null_mut();
    }
    let Ok(path_str) = unsafe { CStr::from_ptr(path) }.to_str() else {
        return ptr::null_mut();
    };
    match LlmjpTokenizer::from_file(path_str) {
        Ok(inner) => Box::into_raw(Box::new(LlmjpTokenizerHandle { inner })),
        Err(_) => ptr::null_mut(),
    }
}

#[no_mangle]
pub extern "C" fn llmjp_tok_free(handle: *mut LlmjpTokenizerHandle) {
    if !handle.is_null() {
        unsafe {
            drop(Box::from_raw(handle));
        }
    }
}

#[no_mangle]
pub extern "C" fn llmjp_tok_vocab_size(handle: *const LlmjpTokenizerHandle) -> usize {
    if handle.is_null() {
        return 0;
    }
    unsafe { (*handle).inner.vocab_size() }
}

#[no_mangle]
pub extern "C" fn llmjp_tok_eos_return_id(handle: *const LlmjpTokenizerHandle) -> u32 {
    if handle.is_null() {
        return 2;
    }
    unsafe { (*handle).inner.harmony_ids().ret }
}

#[no_mangle]
pub extern "C" fn llmjp_tok_eos_call_id(handle: *const LlmjpTokenizerHandle) -> u32 {
    if handle.is_null() {
        return 13;
    }
    unsafe { (*handle).inner.harmony_ids().call }
}

#[no_mangle]
pub extern "C" fn llmjp_tok_encode(
    handle: *const LlmjpTokenizerHandle,
    text: *const c_char,
    add_special_tokens: bool,
) -> LlmjpTokenArray {
    if handle.is_null() || text.is_null() {
        return LlmjpTokenArray {
            data: ptr::null_mut(),
            len: 0,
        };
    }
    let Ok(s) = unsafe { CStr::from_ptr(text) }.to_str() else {
        return LlmjpTokenArray {
            data: ptr::null_mut(),
            len: 0,
        };
    };
    match unsafe { (*handle).inner.encode(s, add_special_tokens) } {
        Ok(mut ids) => {
            ids.shrink_to_fit();
            let len = ids.len();
            let data = ids.as_mut_ptr();
            std::mem::forget(ids);
            LlmjpTokenArray { data, len }
        }
        Err(_) => LlmjpTokenArray {
            data: ptr::null_mut(),
            len: 0,
        },
    }
}

#[no_mangle]
pub extern "C" fn llmjp_tok_decode(
    handle: *const LlmjpTokenizerHandle,
    ids: *const u32,
    len: usize,
    skip_special_tokens: bool,
) -> *mut c_char {
    if handle.is_null() || (ids.is_null() && len > 0) {
        return ptr::null_mut();
    }
    let slice = if len == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(ids, len) }
    };
    match unsafe { (*handle).inner.decode(slice, skip_special_tokens) } {
        Ok(s) => CString::new(s).map(CString::into_raw).unwrap_or(ptr::null_mut()),
        Err(_) => ptr::null_mut(),
    }
}

/// Formats messages JSON + options JSON into Harmony prompt string.
#[no_mangle]
pub extern "C" fn llmjp_tok_format_chat_json(
    handle: *const LlmjpTokenizerHandle,
    messages_json: *const c_char,
    options_json: *const c_char,
) -> *mut c_char {
    if handle.is_null() || messages_json.is_null() || options_json.is_null() {
        return ptr::null_mut();
    }
    let Ok(m_str) = unsafe { CStr::from_ptr(messages_json) }.to_str() else {
        return ptr::null_mut();
    };
    let Ok(o_str) = unsafe { CStr::from_ptr(options_json) }.to_str() else {
        return ptr::null_mut();
    };
    let Ok(messages) = serde_json::from_str::<Vec<ChatMessage>>(m_str) else {
        return ptr::null_mut();
    };
    let Ok(opts) = serde_json::from_str::<ChatFormatOptions>(o_str) else {
        return ptr::null_mut();
    };
    let rendered = unsafe { (*handle).inner.format_chat(&messages, &opts) };
    CString::new(rendered)
        .map(CString::into_raw)
        .unwrap_or(ptr::null_mut())
}

#[no_mangle]
pub extern "C" fn llmjp_tok_stream_create(
    handle: *const LlmjpTokenizerHandle,
    initial_channel: *const c_char,
) -> *mut LlmjpStreamHandle {
    if handle.is_null() {
        return ptr::null_mut();
    }
    let ch = if initial_channel.is_null() {
        None
    } else {
        unsafe { CStr::from_ptr(initial_channel) }.to_str().ok()
    };
    let parser = unsafe { (*handle).inner.create_stream_parser(ch) };
    Box::into_raw(Box::new(LlmjpStreamHandle { inner: parser }))
}

/// Pushes one generated token ID and returns a JSON-encoded HarmonyStreamEvent.
#[no_mangle]
pub extern "C" fn llmjp_tok_stream_push_json(
    handle: *const LlmjpTokenizerHandle,
    stream: *mut LlmjpStreamHandle,
    token_id: u32,
) -> *mut c_char {
    if handle.is_null() || stream.is_null() {
        return ptr::null_mut();
    }
    let event = unsafe { (*stream).inner.push_token(&(*handle).inner, token_id) };
    match serde_json::to_string(&event) {
        Ok(json) => CString::new(json)
            .map(CString::into_raw)
            .unwrap_or(ptr::null_mut()),
        Err(_) => ptr::null_mut(),
    }
}

#[no_mangle]
pub extern "C" fn llmjp_tok_stream_free(stream: *mut LlmjpStreamHandle) {
    if !stream.is_null() {
        unsafe {
            drop(Box::from_raw(stream));
        }
    }
}

#[no_mangle]
pub extern "C" fn llmjp_tok_string_free(s: *mut c_char) {
    if !s.is_null() {
        unsafe {
            drop(CString::from_raw(s));
        }
    }
}

#[no_mangle]
pub extern "C" fn llmjp_tok_array_free(arr: LlmjpTokenArray) {
    if !arr.data.is_null() && arr.len > 0 {
        unsafe {
            drop(Vec::from_raw_parts(arr.data, arr.len, arr.len));
        }
    }
}
