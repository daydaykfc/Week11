#include "ahash.h"

#ifdef __AVX__
#include <immintrin.h>
#endif

// the hash is split in two : the low TAGBITS bits go into the
// ctrl byte as a tag, the rest of it picks the home bucket
#define TAGBITS 7
#define TAGMASK 0x7f
// load factor is worked out as a percentage
#define PERCENT 100
// slots per hex digit in the ahash_ctrl() output
#define HEXTET 4
// sizes used by test()
#define TESTKEYS 500
#define TESTDEL  400
// for the little hash function used by test()
#define TESTSEED 5381
#define TESTMULT 33

ctrl tagof(uint32_t h)
{
   return (ctrl)(h & TAGMASK);
}

int homebucket(const ahash* a, uint32_t h)
{
   return (int)((h >> TAGBITS) % a->numbuckets);
}

#ifdef __AVX__
// find the slot holding k, or -1 if its not in the table.
// checks a whole bucket of ctrl bytes in one go
int findkey(const ahash* a, const char* k, uint32_t h)
{
   ctrl tag = tagof(h);
   int b = homebucket(a, h);
   __m128i want = _mm_set1_epi8((char)tag);
   __m128i emp  = _mm_set1_epi8((char)EMPTY);
   for(int i = 0; i < a->numbuckets; i++){
      int bkt = (b + i) % a->numbuckets;
      __m128i c = _mm_loadu_si128((const __m128i*)(a->c + bkt*PERBUCKET));
      unsigned match = (unsigned)_mm_movemask_epi8(_mm_cmpeq_epi8(c, want));
      while(match){
         int s = __builtin_ctz(match);
         int idx = bkt*PERBUCKET + s;
         if(strcmp(a->d[idx].k, k) == 0){
            return idx;
         }
         match &= match - 1;
      }
      // an empty slot in this bucket means the chain ends here
      if(_mm_movemask_epi8(_mm_cmpeq_epi8(c, emp))){
         return -1;
      }
   }
   return -1;
}
#else
// find the slot holding k, or -1 if its not in the table.
// plain version : compare the buckets one byte at a time
int findkey(const ahash* a, const char* k, uint32_t h)
{
   ctrl tag = tagof(h);
   int b = homebucket(a, h);
   for(int i = 0; i < a->numbuckets; i++){
      int bkt = (b + i) % a->numbuckets;
      for(int s = 0; s < PERBUCKET; s++){
         int idx = bkt*PERBUCKET + s;
         if(a->c[idx] == EMPTY){
            return -1;
         }
         if(a->c[idx] == tag && strcmp(a->d[idx].k, k) == 0){
            return idx;
         }
      }
   }
   return -1;
}
#endif

#ifdef __AVX__
// first free (empty or tombstoned) slot along the probe chain
int findfree(const ahash* a, uint32_t h)
{
   int b = homebucket(a, h);
   for(int i = 0; i < a->numbuckets; i++){
      int bkt = (b + i) % a->numbuckets;
      __m128i c = _mm_loadu_si128((const __m128i*)(a->c + bkt*PERBUCKET));
      // movemask grabs the top bit of each ctrl byte, which is
      // set for both EMPTY and TOMBSTONE - i.e. the free slots
      unsigned frees = (unsigned)_mm_movemask_epi8(c);
      if(frees){
         return bkt*PERBUCKET + __builtin_ctz(frees);
      }
   }
   return -1;
}
#else
int findfree(const ahash* a, uint32_t h)
{
   int b = homebucket(a, h);
   for(int i = 0; i < a->numbuckets; i++){
      int bkt = (b + i) % a->numbuckets;
      for(int s = 0; s < PERBUCKET; s++){
         int idx = bkt*PERBUCKET + s;
         if(a->c[idx] == EMPTY || a->c[idx] == TOMBSTONE){
            return idx;
         }
      }
   }
   return -1;
}
#endif

// make a fresh empty table with the given number of buckets
ahash* mktable(int nb, uint32_t (*f)(const char *str))
{
   ahash* a = (ahash*)calloc(1, sizeof(ahash));
   if(!a){
      return NULL;
   }
   a->numbuckets = nb;
   a->hashfunc = f;
   a->c = (ctrl*)malloc(sizeof(ctrl) * nb * PERBUCKET);
   a->d = (data*)malloc(sizeof(data) * nb * PERBUCKET);
   if(!a->c || !a->d){
      free(a->c);
      free(a->d);
      free(a);
      return NULL;
   }
   for(int i = 0; i < nb * PERBUCKET; i++){
      a->c[i] = EMPTY;
   }
   return a;
}

// rebuild the table with a different number of buckets
bool rehash(ahash** p, int newbuckets)
{
   ahash* old = *p;
   ahash* nu = mktable(newbuckets, old->hashfunc);
   if(!nu){
      return false;
   }
   // move the live keys across, tombstones get dropped
   for(int i = 0; i < old->numbuckets*PERBUCKET; i++){
      if(old->c[i] != EMPTY && old->c[i] != TOMBSTONE){
         uint32_t h = nu->hashfunc(old->d[i].k);
         int s = findfree(nu, h);
         nu->c[s] = tagof(h);
         strcpy(nu->d[s].k, old->d[i].k);
         strcpy(nu->d[s].v, old->d[i].v);
         nu->nkeys++;
      }
   }
   free(old->c);
   free(old->d);
   free(old);
   *p = nu;
   return true;
}

ahash* ahash_init(uint32_t (*f)(const char *str))
{
   return mktable(INITBUCKETS, f);
}

bool ahash_insert(ahash** p, const char* k, const char* v)
{
   ahash* a = *p;
   uint32_t h = a->hashfunc(k);
   int s = findkey(a, k, h);
   if(s >= 0){
      // key already in, just update the value
      strcpy(a->d[s].v, v);
      return true;
   }
   // grow first if this insert would push the load over MAXLOAD
   if((a->nkeys + a->ntombs + 1) * PERCENT > a->numbuckets*PERBUCKET * MAXLOAD){
      if(!rehash(p, a->numbuckets * EXPANDFACT)){
         return false;
      }
      a = *p;
   }
   s = findfree(a, h);
   if(s < 0){
      return false;
   }
   if(a->c[s] == TOMBSTONE){
      a->ntombs--;
   }
   a->c[s] = tagof(h);
   strcpy(a->d[s].k, k);
   strcpy(a->d[s].v, v);
   a->nkeys++;
   return true;
}

bool ahash_isin(const ahash* a, const char* k, char* v)
{
   int s = findkey(a, k, a->hashfunc(k));
   if(s < 0){
      return false;
   }
   strcpy(v, a->d[s].v);
   return true;
}

bool ahash_delete(ahash** p, const char* k)
{
   ahash* a = *p;
   int s = findkey(a, k, a->hashfunc(k));
   if(s < 0){
      return false;
   }
   a->c[s] = TOMBSTONE;
   a->nkeys--;
   a->ntombs++;
   // more tombstones than keys -> shrink and rehash to clear them
   if(a->ntombs > a->nkeys && a->numbuckets > INITBUCKETS){
      int nb = a->numbuckets / SHRINKFACT;
      if(nb < INITBUCKETS){
         nb = INITBUCKETS;
      }
      rehash(p, nb);
   }
   return true;
}

void ahash_free(ahash** p)
{
   if(p && *p){
      free((*p)->c);
      free((*p)->d);
      free(*p);
      *p = NULL;
   }
}

// one hex digit (4 slots) of the ctrl summary
char hexdigit(const ahash* a, int first)
{
   int dig = 0;
   for(int i = 0; i < HEXTET; i++){
      dig <<= 1;
      if(a->c[first + i] != EMPTY && a->c[first + i] != TOMBSTONE){
         dig |= 1;
      }
   }
   return "0123456789ABCDEF"[dig];
}

char* ahash_ctrl(const ahash* a, char* ret)
{
   if(!a || !ret){
      return NULL;
   }
   char* r = ret;
   for(int b = 0; b < a->numbuckets; b++){
      if(b > 0){
         *r++ = '|';
      }
      // 16 slots -> 4 hex digits, slot 0 is the leftmost bit
      for(int g = 0; g < PERBUCKET/HEXTET; g++){
         *r++ = hexdigit(a, b*PERBUCKET + g*HEXTET);
      }
   }
   *r = '\0';
   return ret;
}

// my own little hash so test() doesnt rely on the drivers functions
uint32_t testhash(const char* s)
{
   uint32_t h = TESTSEED;
   while(*s){
      h = h*TESTMULT + (unsigned char)*s++;
   }
   return h;
}

// the basics : insert, lookup, update, delete
void test_basics(void)
{
   char v[MAXKV];
   ahash* a = ahash_init(testhash);
   assert(a);
   assert(ahash_insert(&a, "hello", "world"));
   assert(ahash_isin(a, "hello", v));
   assert(strcmp(v, "world") == 0);
   assert(ahash_insert(&a, "hello", "there"));
   assert(ahash_isin(a, "hello", v));
   assert(strcmp(v, "there") == 0);
   assert(!ahash_isin(a, "nope", v));
   assert(ahash_delete(&a, "hello"));
   assert(!ahash_isin(a, "hello", v));
   assert(!ahash_delete(&a, "hello"));
   ahash_free(&a);
   assert(a == NULL);
}

// force a few resizes and make sure nothing gets lost
void test_growshrink(void)
{
   char v[MAXKV];
   char buf[MAXKV];
   ahash* a = ahash_init(testhash);
   for(int i = 0; i < TESTKEYS; i++){
      sprintf(buf, "key%d", i);
      assert(ahash_insert(&a, buf, buf));
   }
   for(int i = 0; i < TESTKEYS; i++){
      sprintf(buf, "key%d", i);
      assert(ahash_isin(a, buf, v));
      assert(strcmp(buf, v) == 0);
   }
   // delete most of them so the table shrinks again
   for(int i = 0; i < TESTDEL; i++){
      sprintf(buf, "key%d", i);
      assert(ahash_delete(&a, buf));
   }
   for(int i = TESTDEL; i < TESTKEYS; i++){
      sprintf(buf, "key%d", i);
      assert(ahash_isin(a, buf, v));
   }
   ahash_free(&a);
   assert(a == NULL);
}

void test(void)
{
   test_basics();
   test_growshrink();
}
