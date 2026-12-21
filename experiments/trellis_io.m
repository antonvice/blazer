// Optional, read-only macOS diagnostic. GFX traffic is system-wide.
#import <Foundation/Foundation.h>
#include <time.h>
extern CFDictionaryRef IOReportCopyChannelsInGroup(CFStringRef,CFStringRef,uint64_t,uint64_t,uint64_t);
extern CFTypeRef IOReportCreateSubscription(void*,CFMutableDictionaryRef,CFMutableDictionaryRef*,uint64_t,CFTypeRef);
extern CFDictionaryRef IOReportCreateSamples(CFTypeRef,CFMutableDictionaryRef,CFTypeRef);
extern CFDictionaryRef IOReportCreateSamplesDelta(CFDictionaryRef,CFDictionaryRef,CFTypeRef);
extern CFStringRef IOReportChannelGetChannelName(CFDictionaryRef);
extern CFStringRef IOReportChannelGetUnitLabel(CFDictionaryRef);
extern int64_t IOReportSimpleGetIntegerValue(CFDictionaryRef,int);

int main(){@autoreleasepool{
    CFDictionaryRef all=IOReportCopyChannelsInGroup(CFSTR("AMC Stats"),CFSTR("Perf Counters"),0,0,0);
    if(!all)return 2;
    CFMutableDictionaryRef channels=CFDictionaryCreateMutableCopy(NULL,0,all),active=NULL;
    CFTypeRef sub=IOReportCreateSubscription(NULL,channels,&active,0,NULL);
    if(!sub)return 3;
    CFDictionaryRef a=IOReportCreateSamples(sub,channels,NULL);
    if(!a)return 4;
    uint64_t last=clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
    puts("{}");fflush(stdout);
    while(getchar()!=EOF)@autoreleasepool{
        CFDictionaryRef b=IOReportCreateSamples(sub,channels,NULL);
        uint64_t now=clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
        if(!b)return 5;
        NSDictionary *delta=CFBridgingRelease(IOReportCreateSamplesDelta(a,b,NULL));
        NSMutableDictionary *sample=[@{@"ns":@(now-last)} mutableCopy];
        for(NSDictionary* row in delta[@"IOReportChannels"]){
            CFDictionaryRef c=(__bridge CFDictionaryRef)row;
            NSString *key=(__bridge NSString*)IOReportChannelGetChannelName(c);
            if(![key hasPrefix:@"GFX"])continue;
            if(!CFEqual(IOReportChannelGetUnitLabel(c),CFSTR("B"))||sample[key])return 6;
            sample[key]=@(IOReportSimpleGetIntegerValue(c,0));
        }
        if(!sample[@"GFX DCS RD"]||!sample[@"GFX DCS WR"])return 7;
        NSData *data=[NSJSONSerialization dataWithJSONObject:sample options:0 error:nil];
        fwrite(data.bytes,1,data.length,stdout);puts("");fflush(stdout);
        last=now;CFRelease(a);a=b;
    }
    CFRelease(a);CFRelease(sub);CFRelease(channels);CFRelease(all);if(active)CFRelease(active);
}}
