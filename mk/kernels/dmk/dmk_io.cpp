// mk41 decode megakernel, role IO (stage k01_census_sim). One source per role so the JIT cache names the role;
// the body is dmk_main.hpp (role IO section), compiled for BRISC, NCRISC and (roles with TRISC work) the 3 TRISCs.
#define MK_ROLE_ID 7
#include "dmk_main.hpp"
