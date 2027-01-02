export function validSeed(seed) {
  return /^\d{1,20}$/.test(seed) && BigInt(seed) <= 18446744073709551615n;
}
