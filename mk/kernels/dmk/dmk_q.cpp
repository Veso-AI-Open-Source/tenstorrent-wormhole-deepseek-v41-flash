// mk41 decode megakernel, role Q (stage k01_census_sim). One source per role so the JIT cache names the role;
// the body is dmk_main.hpp (role Q section), compiled for BRISC, NCRISC and (roles with TRISC work) the 3 TRISCs.
#define MK_ROLE_ID 3
#include "dmk_main.hpp"
