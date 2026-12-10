//! Test-only incremental SHA-256 (FIPS 180-4) for the parity harness, so
//! pinned digests need no extra crate dependency. Checked against the NIST
//! example vectors below.

use std::fmt::Write as _;
use std::fs;
use std::io::Read;
use std::path::Path;

const SHA256_H0: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

/// Incremental SHA-256 over an in-memory state.
struct Sha256 {
    state: [u32; 8],
    pending: [u8; 64],
    pending_len: usize,
    message_len: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self {
            state: SHA256_H0,
            pending: [0; 64],
            pending_len: 0,
            message_len: 0,
        }
    }
}

impl Sha256 {
    fn update(&mut self, mut data: &[u8]) {
        self.message_len = self
            .message_len
            .wrapping_add(u64::try_from(data.len()).expect("slice length fits u64"));
        while !data.is_empty() {
            if self.pending_len == 0 && data.len() >= 64 {
                let mut block = [0_u8; 64];
                block.copy_from_slice(&data[..64]);
                self.compress(&block);
                data = &data[64..];
            } else {
                let take = (64 - self.pending_len).min(data.len());
                self.pending[self.pending_len..self.pending_len + take]
                    .copy_from_slice(&data[..take]);
                self.pending_len += take;
                data = &data[take..];
                if self.pending_len == 64 {
                    let block = self.pending;
                    self.compress(&block);
                    self.pending_len = 0;
                }
            }
        }
    }

    fn finish_hex(mut self) -> String {
        let bit_len = self.message_len.wrapping_mul(8);
        self.update(&[0x80]);
        while self.pending_len != 56 {
            self.update(&[0]);
        }
        self.update(&bit_len.to_be_bytes());
        Self::hex(self)
    }

    /// Lowercase hex of the finalized state.
    fn hex(Self { state, .. }: Self) -> String {
        let mut hex = String::with_capacity(64);
        for word in state {
            let _ = write!(hex, "{word:08x}");
        }
        hex
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut schedule = [0_u32; 64];
        for (word, chunk) in schedule.iter_mut().zip(block.as_chunks::<4>().0) {
            let mut bytes = [0_u8; 4];
            bytes.copy_from_slice(chunk);
            *word = u32::from_be_bytes(bytes);
        }
        for idx in 16..schedule.len() {
            let x15 = schedule[idx - 15];
            let x02 = schedule[idx - 2];
            let s0 = x15.rotate_right(7) ^ x15.rotate_right(18) ^ (x15 >> 3);
            let s1 = x02.rotate_right(17) ^ x02.rotate_right(19) ^ (x02 >> 10);
            schedule[idx] = schedule[idx - 16]
                .wrapping_add(s0)
                .wrapping_add(schedule[idx - 7])
                .wrapping_add(s1);
        }
        let [
            mut va,
            mut vb,
            mut vc,
            mut vd,
            mut ve,
            mut vf,
            mut vg,
            mut vh,
        ] = self.state;
        for (&constant, &word) in SHA256_K.iter().zip(&schedule) {
            let big_s1 = ve.rotate_right(6) ^ ve.rotate_right(11) ^ ve.rotate_right(25);
            let choose = (ve & vf) ^ ((!ve) & vg);
            let sum1 = vh
                .wrapping_add(big_s1)
                .wrapping_add(choose)
                .wrapping_add(constant)
                .wrapping_add(word);
            let big_s0 = va.rotate_right(2) ^ va.rotate_right(13) ^ va.rotate_right(22);
            let majority = (va & vb) ^ (va & vc) ^ (vb & vc);
            let sum2 = big_s0.wrapping_add(majority);
            vh = vg;
            vg = vf;
            vf = ve;
            ve = vd.wrapping_add(sum1);
            vd = vc;
            vc = vb;
            vb = va;
            va = sum1.wrapping_add(sum2);
        }
        for (state, value) in self.state.iter_mut().zip([va, vb, vc, vd, ve, vf, vg, vh]) {
            *state = state.wrapping_add(value);
        }
    }
}

/// Lowercase hex SHA-256 of `data`.
pub(super) fn sha256_hex(data: &[u8]) -> String {
    let mut hasher = Sha256::default();
    hasher.update(data);
    hasher.finish_hex()
}

/// Lowercase hex SHA-256 of a file, streamed in 64 KiB chunks.
pub(super) fn file_sha256(path: &Path) -> String {
    let mut file = fs::File::open(path).expect("open checkpoint");
    let mut hasher = Sha256::default();
    let mut buffer = vec![0_u8; 64 * 1024];
    loop {
        let read = file.read(&mut buffer).expect("read checkpoint");
        if read == 0 {
            return hasher.finish_hex();
        }
        hasher.update(&buffer[..read]);
    }
}

#[test]
fn sha256_matches_nist_vectors() {
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    // 56 bytes: the padding spills into a second block.
    assert_eq!(
        sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
    // One million `a`s, fed through the incremental path in uneven chunks.
    let million = vec![b'a'; 1_000_000];
    let mut hasher = Sha256::default();
    hasher.update(&million[..3]);
    hasher.update(&million[3..1003]);
    hasher.update(&million[1003..]);
    assert_eq!(
        hasher.finish_hex(),
        "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
    );
}
